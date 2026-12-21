"""Cross-fit a small right-multiplicative correction on the original 50 ms mixture."""
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import torch
from scipy.spatial.transform import Rotation

from attitude_compensated_rolling import masks_for
from attitude_forecast import DT, OUT as BASE, orientation, rotation_target
from calibrate_multiscene import segment
from experiment import SEEDS
from generalization import RECORDS
from heterogeneous_branches import adapt, gru_encoder, normalize
from learn_dynamic_share import OUT as ROLLING, recent_share
from offline_multiscene import OUT as FOLDS, Recording, balanced_scale, fit_mlp, standardize
from classic_benchmarks import DeltaMLP
from protocol import NAME, ROOT
from residual_forecast import OUT as RESIDUAL, STEPS
from update_gates import OUT as UPDATE, similarity

OUT = ROOT/'attitude_output_correction_results'
RIDGE = .1
SPLITS = pd.read_csv(FOLDS/'splits.csv').set_index(['record','role'])


def inner_frozen(task):
    excluded, scratch = task
    names = [NAME, *(n for n in RECORDS if n not in excluded)]
    train, val = [], []
    for role, buf in [('train',train),('val',val)]:
        for name in names:
            ticks,x,_ = segment(name,SPLITS.loc[name,role])
            buf.append((x, rotation_target(name,ticks).astype('f')))
    mean,sd = balanced_scale(train)
    def tensors(part):
        return [(standardize(x,mean,sd),torch.from_numpy(y)) for x,y in part]
    train,val = tensors(train),tensors(val)
    cal = {n:standardize(segment(n,SPLITS.loc[n,'train'])[1],mean,sd) for n in excluded}
    for seed in SEEDS:
        model,_,_ = fit_mlp(train,val,mean,sd,seed,scratch/f'inner_{excluded[0]}_{excluded[1]}_{seed}.pt')
        with torch.inference_mode():
            for outer,name in (excluded,excluded[::-1]):
                np.save(scratch/f'{outer}_{name}_{seed}.npy',model(cal[name]).numpy())
    print('Cross-fit',excluded,flush=True)


def auxiliary(x):
    # Four consecutive 50 ms block means, encoded as the last level and three changes.
    blocks = x[:,:,3:12].astype(float).reshape(len(x),4,5,9).mean(2)
    changes = np.diff(blocks,axis=1).reshape(len(x),27)
    span = blocks[:,-1]-blocks[:,0]
    interaction = (span[:,:3,None]*span[:,None,3:]).reshape(len(x),18)
    return np.column_stack((blocks[:,-1],changes,interaction))


def features(raw,disagreement,center,scale,pivot):
    z = np.clip((raw-center)/scale,-5,5)
    gate = disagreement/(pivot+disagreement)
    return gate[:,None]*np.column_stack((np.ones(len(raw)),z))


def fit_correction(parts):
    # The objective is each calibration record's mean loss, averaged across records.
    center = np.mean([a.mean(0) for a,_,_ in parts],axis=0)
    scale = np.sqrt(np.mean([((a-center)**2).mean(0) for a,_,_ in parts],axis=0)).clip(1e-8)
    pivot = max(np.mean([np.median(d) for _,d,_ in parts]),1e-8)
    gram = np.zeros((len(center)+1,len(center)+1))
    rhs = np.zeros((len(center)+1,3))
    for a,d,y in parts:
        h = features(a,d,center,scale,pivot)
        gram += h.T@h/(len(parts)*len(h))
        rhs += h.T@y/(len(parts)*len(h))
    weights = np.linalg.solve(gram+RIDGE*np.eye(len(gram)),rhs)
    return dict(center=center,scale=scale,pivot=pivot,weights=weights)


def replay_online(x,ticks,name,encoders,hidden_scales,cfg):
    data = dict(z=standardize(x,cfg['mu'],cfg['sd']).numpy(),current=x[:,-1,:3],
                y=rotation_target(name,ticks),t=ticks/100)
    context = similarity(data,cfg['scales'],STEPS)
    online = {}
    for seed,encode in encoders.items():
        h,prior = encode(data)
        _,online[seed] = adapt(data,normalize(h,hidden_scales[seed]),prior,context,
                               cfg['floor'],cfg['penalty'],STEPS)
    return online


def combine(ticks,name,fold,frozen,online):
    y = rotation_target(name,ticks)
    w = recent_share(ticks,frozen,online,y,fold.base,fold.ticks,STEPS)
    prediction = orientation(name)[ticks]*Rotation.from_rotvec(DT*(frozen+w[:,None]*(online-frozen)))
    return prediction,np.linalg.norm(online-frozen,axis=1),w


def score(scratch):
    events = pd.read_csv(ROOT/'sensor_contribution_results/events.csv')
    with np.load(RESIDUAL/'scale.npz') as sc, np.load(UPDATE/'settings.npz') as update:
        cfg = dict(mu=sc['mu'],sd=sc['sd'],scales=update['scales'],
                   floor=float(update['floor']),penalty=float(update['penalty']))
    train = segment(NAME,SPLITS.loc[NAME,'train'])[1]
    source = dict(z=standardize(train,cfg['mu'],cfg['sd']).numpy(),current=train[:,-1,:3])
    encoders = {s:gru_encoder(s,BASE) for s in SEEDS}
    hscale = {s:np.sqrt((enc(source)[0]**2).mean(0)).clip(1e-6) for s,enc in encoders.items()}
    calibration = {}
    for name in RECORDS:
        ticks,x,_ = segment(name,SPLITS.loc[name,'train'])
        calibration[name] = (ticks,auxiliary(x),replay_online(x,ticks,name,encoders,hscale,cfg))
    rows = []
    manifest = []
    alignment = []
    for fold in pd.read_csv(ROLLING/'settings.csv').itertuples():
        held = fold.held
        # The archive supplies the immutable original predictions. Recreate the branch
        # outputs only to obtain disagreement and to verify the archived predictions.
        rec = Recording(held)
        with np.load(BASE/held/f'forecast_{held}.npz') as saved:
            ticks = saved['ticks']
            truth = Rotation.from_quat(saved['target_xyzw'])
            original = {s:Rotation.from_quat(saved[f'rolling_xyzw_{s}']) for s in SEEDS}
            shares = {s:saved[f'online_share_{s}'] for s in SEEDS}
        np.testing.assert_allclose((truth.inv()*orientation(held)[ticks+STEPS]).magnitude(),0,atol=1e-12)
        x,_ = rec.part(ticks)
        a = auxiliary(x)
        online = replay_online(x,ticks,held,encoders,hscale,cfg)
        with np.load(FOLDS/held/'scale.npz') as sc:
            z = standardize(x,sc['mean'],sc['scale'])
            mlp = DeltaMLP(sc['mean'],sc['scale']).eval()
            masks = masks_for(rec,ticks,float(sc['threshold']),events.query('held==@held'))
        names = [n for n in RECORDS if n!=held]
        trace = dict(ticks=ticks)
        for seed in SEEDS:
            parts = []
            for n in names:
                t,raw,on = calibration[n]
                f = np.load(scratch/f'{held}_{n}_{seed}.npy').astype(float)
                pred,d,_ = combine(t,n,fold,f,on[seed])
                error = (pred.inv()*orientation(n)[t+STEPS]).as_rotvec()
                parts.append((raw,d,error))
                manifest.append((held,seed,n,len(t),t[0],t[-1],t[-1]+STEPS))
            params = fit_correction(parts)
            np.savez(OUT/f'head_{held}_{seed}.npz',calibration_records=names,**params)
            mlp.load_state_dict(torch.load(BASE/held/f'MLP_{seed}.pt',weights_only=True))
            with torch.inference_mode():
                frozen = mlp(z).numpy().astype(float)
            pred,d,w = combine(ticks,held,fold,frozen,online[seed])
            assert (original[seed].inv()*pred).magnitude().max() < 1e-8
            np.testing.assert_allclose(w,shares[seed],rtol=0,atol=2e-7)
            h = features(a,d,params['center'],params['scale'],params['pivot'])
            correction = h@params['weights']
            corrected = original[seed]*Rotation.from_rotvec(correction)
            trace[f'corrected_xyzw_{seed}'] = corrected.as_quat()
            err0 = np.rad2deg((original[seed].inv()*truth).magnitude())
            err1 = np.rad2deg((corrected.inv()*truth).magnitude())
            remaining = np.rad2deg((original[seed].inv()*truth).as_rotvec())
            applied = np.rad2deg(correction)
            for group,mask in masks.items():
                if mask.any():
                    before,after = [np.sqrt(np.mean(e[mask]**2)) for e in (err0,err1)]
                    alignment.append((held,seed,group,np.sum(applied[mask]**2,axis=1).mean(),
                                      2*np.sum(applied[mask]*remaining[mask],axis=1).mean()))
                    rows.append((held,seed,group,int(mask.sum()),before,after,after-before,
                                 np.rad2deg(np.linalg.norm(correction[mask],axis=1)).mean()))
        np.savez_compressed(OUT/f'forecast_{held}.npz',**trace)
        print('Scored',held,flush=True)
    pd.DataFrame(manifest,columns=['held','seed','calibration','n','first','last','last_target']).to_csv(
        OUT/'calibration.csv',index=False)
    df = pd.DataFrame(rows,columns=['held','seed','group','n','original','corrected','delta','mean_correction_deg'])
    archive = pd.read_csv(ROOT/'attitude_compensated_rolling_results/metrics.csv')
    check = df.merge(archive,on=['held','seed','group','n'],validate='one_to_one',suffixes=('','_ref'))
    assert len(check)==len(df)==len(archive)
    np.testing.assert_allclose(check.original,check.original_ref,atol=1e-7,rtol=0)
    pd.DataFrame(alignment,columns=['held','seed','group','correction_energy_deg2',
                                   'twice_alignment_deg2']).to_csv(OUT/'alignment.csv',index=False)
    df.to_csv(OUT/'metrics.csv',index=False)
    records = df.drop(columns='seed').groupby(['held','group','n']).mean()
    records.to_csv(OUT/'by_record.csv')
    groups = records.groupby('group').mean()
    groups['records_improved'] = records.delta.lt(0).groupby('group').sum()
    groups['records'] = records.groupby('group').size()
    groups.to_csv(OUT/'summary.csv')
    print(groups.round(6).to_string())


if __name__=='__main__':
    OUT.mkdir(exist_ok=True)
    with TemporaryDirectory() as tmp:
        scratch = Path(tmp)
        with ProcessPoolExecutor(max_workers=4) as pool:
            list(pool.map(inner_frozen,[(pair,scratch) for pair in combinations(RECORDS,2)]))
        score(scratch)
