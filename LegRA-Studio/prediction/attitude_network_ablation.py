"""E9: cross-fitted branch ablation of the E8-P attitude predictor (50 ms)."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from itertools import combinations

import numpy as np
import pandas as pd
from scipy.special import ndtr
from scipy.spatial.transform import Rotation

from attitude_gaussian_risk import OUT as E8, fit_gaussian, gaussian_actions, predict, RIDGE
from attitude_relative_risk import CORE, E6, EPS, PAPER, ROOT, SEEDS, build, risk_inputs, sensors, slices_for
from protocol import NAME

OUT = ROOT/'attitude_network_ablation_results'
BANK = OUT/'reference'
GROUPS = ('A','B','C','D')


def pack_probability(model):
    """Fold E8's affine scalers into the coefficients for inference only."""
    mean = model['beta'][1:]/model['xs']
    logvar = model['g'][1:]/model['vs']
    assert mean.shape==(251,) and logvar.shape==(16,) and model['ym']>0
    return dict(projection=mean[:-5].reshape(3,82), extra=mean[-5:],
                offset=model['beta'][0]-model['xc']@mean,
                logvar=logvar, logvar_offset=model['g'][0]-model['vc']@logvar,
                scale=model['scale'])


def compact_probability(packed, inputs):
    """Compute only E8-P. The target RMS cancels from the mean/SD ratio."""
    projected = inputs.body@packed['projection'].T
    mean = (np.einsum('ij,ij->i',inputs.direction,projected)
            + inputs.extra@packed['extra'] + packed['offset'])
    logvar = np.log1p(inputs.v[:,1:]/packed['scale'])@packed['logvar'] + packed['logvar_offset']
    return np.where(inputs.angle>EPS,ndtr(-mean*np.exp(-.5*logvar)),.5)


def midpoint_correction(first, second, p):
    """Move from the geodesic midpoint along the same shortest arc as E8-P."""
    p = np.asarray(p)
    if p.shape != (len(first),) or not np.all((p>=0) & (p<=1)):
        raise ValueError('Each origin needs one probability in [0,1]')
    arc = (second.inv()*first).as_rotvec()
    mid = second*Rotation.from_rotvec(.5*arc)
    return mid*Rotation.from_rotvec((p-.5)[:,None]*arc)


def pairs(core, mlp, gru, lstm):
    return {'A':(core,lstm), 'B':(mlp,lstm), 'C':(gru,lstm), 'D':(mlp,gru)}


def validate_metadata(data, held, donor, seed, folds):
    identity = (str(data['outer']),str(data['donor']),int(data['seed']))
    expected = {NAME,*folds}-{held,donor}
    if (identity != (held,donor,seed) or held == donor or len(expected)!=4
            or set(data['fit_names'])!=expected or len(data['fit_names'])!=4):
        raise ValueError(f'Bad inner-fold provenance: {identity}, {data["fit_names"]}')


def references(workers=5):
    import torch
    from attitude_conditional_z import make_reference, RECORDS
    torch.set_num_threads(1)
    BANK.mkdir(parents=True,exist_ok=True)
    export = partial(make_reference,vector_bank=CORE,branch_bank=BANK)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        list(pool.map(export,combinations(RECORDS,2)))
    assert len(list(BANK.glob('*.npz')))==60


def settings():
    return pd.read_csv(ROOT/'dynamic_share_results/settings.csv')


def calibrate(task):
    """One Gaussian fit per ablated pair and outer fold, no test-record statistics."""
    held, key = task
    assert key in GROUPS[1:]
    folds = settings().held.tolist()
    bounds = pd.read_csv(ROOT/'offline_multiscene_results/splits.csv').query(
        "role=='train'").set_index('record')
    logs, parts = [], []
    for donor in folds:
        if donor==held:
            continue
        row = bounds.loc[donor]
        with np.load(ROOT/'attitude_results'/f'orientation_{donor}.npz') as f:
            q = Rotation.from_quat(f['xyzw'])
        for seed in SEEDS:
            name = f'{held}_{donor}_{seed}.npz'
            with np.load(BANK/name) as branches, np.load(E6/'reference'/name) as l, np.load(CORE/name) as c:
                t = branches['ticks']
                for file in (branches,l,c):
                    validate_metadata(file,held,donor,seed,folds)
                    np.testing.assert_array_equal(t,file['ticks'])
                assert (t[0],t[-1],len(t))==(row.first_origin,row.last_origin,row.n)
                assert t[0]-19>=row.first_tick and t[-1]+5<row.stop_tick
                a,b = pairs(None,branches['mlp'],branches['gru'],l['rate'])[key]
                logs.append(dict(held=held,donor=donor,seed=seed,n=len(t),training=','.join(l['fit_names']),
                                 first_tick=t[0],last_target=t[-1]+5))
            parts.append(build(t,sensors(donor),Rotation.from_rotvec(.05*a),
                               Rotation.from_rotvec(.05*b),q[t].inv()*q[t+5]))
    expected = pd.read_csv(E8/'manifest.csv').query("held==@held").reset_index(drop=True)
    pd.testing.assert_frame_equal(pd.DataFrame(logs),expected)
    assert len(parts)==12
    mass = np.concatenate([np.full(len(p.z),1/(len(parts)*len(p.z))) for p in parts])
    x,v,z = [np.concatenate([getattr(p,j) for p in parts]) for j in ('x','v','z')]
    del parts
    model,curve = fit_gaussian(x,v,z,mass)
    assert np.all(np.isfinite(curve)) and np.all(np.diff(curve)<=1e-9)
    np.savez(OUT/f'model_{key}_{held}.npz',**model,objective=curve,ridge=RIDGE,
             donors=[n for n in folds if n!=held],pair=key,held=held)
    print('calibrated',key,held,len(z),len(curve)-1,flush=True)
    return [dict(pair=key,**row) for row in logs]


def calibrate_all(workers=4):
    jobs = [(n,g) for n in settings().held for g in GROUPS[1:]]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        log = pd.DataFrame([r for batch in pool.map(calibrate,jobs) for r in batch])
    assert len(log)==180
    log.to_csv(OUT/'manifest.csv',index=False)


def aggregate(scores):
    keys = ['group','held']
    grouped = scores.groupby(keys)
    if (scores.duplicated(keys+['seed']).any() or not (grouped.n.nunique()==1).all()
            or not all(set(g.seed)==set(SEEDS) for _,g in grouped)):
        raise ValueError('Expected three matching seed runs per record and segment')
    rec = grouped.mean(numeric_only=True).drop(columns='seed').reset_index()
    rec['n'] = rec.n.astype(int)
    summary = rec.groupby('group').mean(numeric_only=True)
    summary['n'] = rec.groupby('group').n.sum()
    summary['records'] = rec.groupby('group').size()
    return rec,summary


def model_for(held, key, folds):
    file = E8/f'model_{held}.npz' if key=='A' else OUT/f'model_{key}_{held}.npz'
    with np.load(file) as f:
        assert set(f['donors'])==set(folds)-{held} and f['ridge']==RIDGE
        if key!='A':
            assert str(f['pair'])==key and str(f['held'])==held
        return dict(f)


def distance(a,b):
    return np.rad2deg((a.inv()*b).magnitude())


def evaluate_fold(held):
    import torch
    from attitude_leg_modulation import (BASE, FOLDS, OUT as LEG, LegModulation, DeltaMLP,
        Recording, online_setup, replay_online, standardize, rotation_target, recent_share)
    from attitude_relative_risk import audit
    torch.set_num_threads(1)
    folds = settings().set_index('held')
    fold = folds.loc[held]
    models = {key:model_for(held,key,folds.index) for key in GROUPS}
    packed_file = OUT/f'compact_A_{held}.npz'
    np.savez(packed_file,**pack_probability(models['A']))
    with np.load(packed_file) as pack:
        compact = dict(pack)
    file = f'forecast_{held}.npz'
    with np.load(BASE/held/file) as ref, np.load(FOLDS/held/'scale.npz') as sc:
        t = ref['ticks']
        start = Rotation.from_quat(ref['start_xyzw'])
        truth = start.inv()*Rotation.from_quat(ref['target_xyzw'])
        mu,sd = sc['mean'],sc['scale']
    windows,_ = Recording(held).part(t)
    target = rotation_target(held,t)
    np.testing.assert_allclose(truth.as_rotvec(),.05*target,atol=1e-12,rtol=0)
    _,setup = online_setup()
    online = replay_online(windows,t,held,*setup)
    z = standardize(windows,mu,sd)
    events = pd.read_csv(ROOT/'sensor_contribution_results/events.csv')
    masks,starts = slices_for(held,t,events)
    scores,checks,trace = [],[],dict(ticks=t)
    for seed in SEEDS:
        state = torch.load(LEG/f'{held}_{seed}.pt',map_location='cpu',weights_only=True)
        assert set(state['training'])=={NAME,*folds.index}-{held}
        model = LegModulation(DeltaMLP(mu,sd)).eval()
        model.load_state_dict(state['weights'])
        with torch.inference_mode():
            f = model(*model.prepare(z,state['diff_rms'])).numpy()
        o = online[seed]
        alpha = recent_share(t,f,o,target,fold.base,fold.ticks)
        with np.load(LEG/file) as c, np.load(PAPER/f'lstm_{held}_{seed}.npz') as l, \
                np.load(E8/f'trace_{held}.npz') as saved:
            for data in (c,l,saved):
                np.testing.assert_array_equal(t,data['ticks'])
            alpha_diff = np.abs(alpha-c[f'online_share_{seed}']).max()
            core = start.inv()*Rotation.from_quat(c[f'rolling_xyzw_{seed}'])
            lstm = Rotation.from_quat(l['rel_xyzw'])
            original_p = saved[f'E8_P_core_{seed}']
            original_m = saved[f'E8_M_core_{seed}']
        core_diff = distance(core,Rotation.from_rotvec(.05*(f+alpha[:,None]*(o-f)))).max()
        assert core_diff<1e-6 and alpha_diff<1e-7, (held,seed,core_diff,alpha_diff)
        mlp,gru = Rotation.from_rotvec(.05*f),Rotation.from_rotvec(.05*o)
        results = dict(rolling=core,mlp=mlp,gru=gru,lstm=lstm)
        for key,(first,second) in pairs(core,mlp,gru,lstm).items():
            part = build(t,sensors(held),first,second,truth)
            if seed==SEEDS[0]:
                audit(t,sensors(held),first,second,truth,part,starts)
            mean,std = predict(models[key],part.x,part.v)
            policies = gaussian_actions(part.angle,mean,std)
            p,m = policies['E8_P'],policies['E8_M']
            results[key] = midpoint_correction(first,second,p)
            results[key+'_M'] = midpoint_correction(first,second,m)
            results[key+'_mid'] = midpoint_correction(first,second,np.full(len(t),.5))
            arc = (second.inv()*first).as_rotvec()
            # A is compared with E8-P's archived frame weights, not just our own formula.
            w = original_p if key=='A' else p
            original = second*Rotation.from_rotvec(w[:,None]*arc)
            err = distance(results[key],original)
            if key=='A':
                np.testing.assert_allclose(p,original_p,rtol=0,atol=1e-9)
                np.testing.assert_allclose(m,original_m,rtol=0,atol=1e-9)
                inputs = risk_inputs(t,sensors(held),first,second,truth)
                packed_p = compact_probability(compact,inputs)
                np.testing.assert_allclose(packed_p,original_p,rtol=0,atol=1e-11)
                results['compact_A'] = midpoint_correction(first,second,packed_p)
                compact_diff = distance(original,results['compact_A']).max()
                assert compact_diff<1e-10
            assert err.max()<1e-9
            checks.append(dict(held=held,seed=seed,pair=key,n=len(t),max_arc_error_deg=err.max(),
                               max_replay_error_deg=core_diff,max_alpha_diff=alpha_diff,
                               max_probability_diff=np.abs(p-w).max() if key=='A' else np.nan,
                               compact_p_diff=np.abs(packed_p-w).max() if key=='A' else np.nan,
                               compact_angle_diff_deg=compact_diff if key=='A' else np.nan,
                               audit_probes=1+len(starts) if seed==SEEDS[0] else 0))
            trace[f'{key}_first_{seed}'] = p
            trace[f'{key}_xyzw_{seed}'] = (start*results[key]).as_quat()
        squared = {method:distance(pred,truth)**2 for method,pred in results.items()}
        for key in GROUPS:
            trace[f'{key}_error_deg_{seed}'] = np.sqrt(squared[key])
        for group,mask in masks.items():
            metrics = {k:np.sqrt(v[mask].mean()) for k,v in squared.items()}
            scores.append(dict(held=held,seed=seed,group=group,n=int(mask.sum()),**metrics))
    np.savez_compressed(OUT/f'trace_{held}.npz',**trace)
    print('verified',held,len(t),'frames x',len(SEEDS),'seeds',flush=True)
    return scores,checks


def replay(workers=4):
    folds = settings().held.tolist()
    manifest = pd.read_csv(OUT/'manifest.csv')
    for key in GROUPS[1:]:
        block = manifest[manifest.pair==key].drop(columns=['pair']).reset_index(drop=True)
        pd.testing.assert_frame_equal(block,pd.read_csv(E8/'manifest.csv'))
    with ProcessPoolExecutor(max_workers=workers) as pool:
        batches = list(pool.map(evaluate_fold,folds))
    df = pd.DataFrame([row for scores,_ in batches for row in scores])
    audit = pd.DataFrame([row for _,checks in batches for row in checks])
    assert len(df)==len(audit)==60
    keys = ['held','seed','group','n']
    old = pd.read_csv(E8/'by_seed.csv').set_index(keys).sort_index()
    paired = df.set_index(keys).sort_index()
    pd.testing.assert_index_equal(old.index,paired.index)
    for reference,new in {'E8_P':'A','E8_M':'A_M','E1':'A_mid'}.items():
        np.testing.assert_allclose(old[reference],paired[new],atol=1e-10,rtol=0)
    np.testing.assert_allclose(old['E8_P'],paired['compact_A'],atol=1e-10,rtol=0)
    rec,summary = aggregate(df)
    previous = pd.read_csv(ROOT/'attitude_lstm_error_fusion_results/summary.csv').set_index('group')
    np.testing.assert_allclose(summary[['rolling','lstm']],previous.loc[summary.index,['core','lstm']],
                               atol=1e-10,rtol=0)
    assert summary.loc['all','n']==99591 and summary.loc['all','records']==5
    assert summary.loc['sustained_stair','n']==10366 and summary.loc['low_rotation','n']==18166
    assert np.isfinite(summary).all().all()
    df.to_csv(OUT/'by_seed.csv',index=False)
    audit.to_csv(OUT/'checks.csv',index=False)
    rec.to_csv(OUT/'by_record.csv',index=False)
    summary.to_csv(OUT/'summary.csv')
    print(summary[['n',*GROUPS,'rolling']].to_string(float_format=lambda x:f'{x:.6f}'))
    print(audit.max_arc_error_deg.max(),'deg max discrepancy')
    print('Model RMSEs in degrees (record balanced), 50 ms, 11/23/47.')


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage',choices=('references','fit','replay','all'),default='all')
    parser.add_argument('--workers',type=int,default=4)
    args = parser.parse_args()
    if args.stage in ('all','references'):
        references(args.workers)
    if args.stage in ('all','fit'):
        calibrate_all(args.workers)
    if args.stage in ('all','replay'):
        replay(args.workers)
