"""E6: spectral-moment ambiguity for 50 ms fusion, with cross-fitted radii."""
import numpy as np
import pandas as pd
from scipy.spatial.transform import Rotation

from attitude_lstm_error_fusion import ROOT, PAPER, SEEDS, HORIZON, dot, slices_for
from attitude_lstm_shrinkage import policy
from attitude_motion_shrinkage import OUT as E5, features, sensors, mmd_scores
from protocol import NAME

OUT = ROOT/'attitude_dro_results'
CORE = ROOT/'attitude_bias_uncertainty_results/reference'
LEVEL = .90
BINS = 10
BASES = ['E1','E2','E4_C','E5_M']
METHODS = BASES+['E6_D','E6_F','E6_M','E6_S']


def weighted_quantile(v, mass, p):
    order = np.argsort(v)
    cdf = mass[order].cumsum()
    return v[order[np.searchsorted(cdf,p*cdf[-1])]]


def gram(a,b):
    return np.column_stack((dot(a,a),dot(b,b),dot(a,b)))


def history(t,window,a,b):
    """Entries A,B,C of the historical 2x2 empirical error Gram matrix."""
    due = t+HORIZON
    lo = np.searchsorted(due,t-window)
    hi = np.searchsorted(due,t)
    prefix = np.vstack((np.zeros(3),gram(a,b).cumsum(axis=0)))
    return (prefix[hi]-prefix[lo])/np.maximum(hi-lo,1)[:,None]


def posthoc_difference(t,window,a,b,h):
    """Six-origin drift of Gram entries, used only for calibration or diagnostics."""
    assert np.all(np.diff(t)==1)
    size = HORIZON+1
    prefix = np.vstack((np.zeros(3),gram(a,b).cumsum(axis=0)))
    future = (prefix[size:]-prefix[:-size])/size
    result = np.full_like(h,np.nan)
    result[:len(future)] = future-h[:len(future)]
    result[:window+HORIZON] = np.nan
    return result


def drift(t,window,a,b,h):
    return scaled_norm(posthoc_difference(t,window,a,b,h),1.)


def scaled_norm(delta,ratio):
    """Spectral norm in a basis with common-mode scale ratio and unit contrast."""
    A,B,C = delta.T
    if ratio==1.:
        return .5*(abs(A+B)+np.hypot(A-B,2*C))
    u = (A+B+2*C)/(2*ratio)
    v = (A+B-2*C)/2
    twice_cross = (A-B)/np.sqrt(ratio)
    return .5*(abs(u+v)+np.hypot(u-v,twice_cross))


def decompose(delta):
    """Frobenius energy in the common and contrast directions of the model pair."""
    A,B,C = delta.T
    common = ((A+B+2*C)/2)**2
    cross = (A-B)**2/2
    contrast = ((A+B-2*C)/2)**2
    total = A*A+B*B+2*C*C
    np.testing.assert_allclose(common+cross+contrast,total,atol=1e-12,rtol=1e-10)
    return np.column_stack((common,cross,contrast))


def robust(h,alpha,rho):
    """Worst-case linear tangent risk, with or without the E4-C regularizer."""
    A,B,C = h.T
    D = A+B-2*C
    S = np.maximum(D,abs(B-A))
    assert np.isfinite(rho).all() and np.all(rho>=0)
    def ratio(num,den):
        return np.divide(num,den,out=np.zeros_like(D),where=D>1e-12)
    raw = .5+ratio(B-A,2*(D+2*rho))
    # alpha=0 is the infinite-penalty limit. This form avoids dividing by alpha.
    reg = .5+ratio(alpha*(B-A),2*(S+2*rho*alpha))
    return np.clip(raw,0,1),np.clip(reg,0,1)


def calibrate(held,window,folds,mu,sd):
    """Out-of-sample motion score and future moment drift on four donors."""
    parts, manifest = [], []
    for donor in folds:
        if donor==held:
            continue
        with np.load(ROOT/'attitude_results'/f'orientation_{donor}.npz') as f:
            q = Rotation.from_quat(f['xyzw'])
        for seed in SEEDS:
            filename = f'{held}_{donor}_{seed}.npz'
            with np.load(CORE/filename) as c, np.load(OUT/'reference'/filename) as l:
                for f in (c,l):
                    assert set(f['fit_names'])=={NAME,*folds}-{held,donor}
                    assert (str(f['outer']),str(f['donor']),int(f['seed']))==(held,donor,seed)
                np.testing.assert_array_equal(c['ticks'],l['ticks'])
                t = l['ticks']
                if seed==SEEDS[0]:
                    origins = t
                    z = (features(sensors(donor),t)-mu)/sd
                    score = mmd_scores(z,window)[:,1]
                    truth = q[t].inv()*q[t+HORIZON]
                np.testing.assert_array_equal(t,origins)
                a = (truth.inv()*Rotation.from_rotvec(.05*c['rate'])).as_rotvec(degrees=True)
                b = (truth.inv()*Rotation.from_rotvec(.05*l['rate'])).as_rotvec(degrees=True)
                delta = posthoc_difference(t,window,a,b,history(t,window,a,b))
                ok = np.isfinite(delta).all(axis=1)
                assert ok.sum()==len(t)-window-2*HORIZON and np.isfinite(score[ok]).all()
                parts.append((score[ok],delta[ok],np.full(ok.sum(),1./ok.sum())))
                manifest.append(dict(held=held,donor=donor,seed=seed,training=','.join(l['fit_names']),
                    epoch=int(l['epoch']),first_tick=t[ok][0],last_tick=t[ok][-1],
                    last_target=t[ok][-1]+2*HORIZON,n=int(ok.sum())))
    score,matrix,mass = (np.concatenate(v) for v in zip(*parts))
    delta = scaled_norm(matrix,1.)
    energy = np.average(decompose(matrix),axis=0,weights=mass)
    ratio = np.sqrt(energy[0]/energy[2])
    structured = scaled_norm(matrix,ratio)
    cuts = weighted_quantile(score,mass,np.arange(1,BINS)/BINS)
    ix = np.searchsorted(cuts,score,side='left')
    fixed = weighted_quantile(delta,mass,LEVEL)
    radii,axes,rows = [],[],[]
    for j in range(BINS):
        use = ix==j
        r = weighted_quantile(delta[use],mass[use],LEVEL)
        s = weighted_quantile(structured[use],mass[use],LEVEL)
        radii.append(r)
        axes.append(s)
        rows.append(dict(held=held,bin=j+1,upper_mmd2=cuts[j] if j<BINS-1 else np.inf,
            n=int(use.sum()),mass=mass[use].sum()/mass.sum(),rho_deg2=r,
            fixed_deg2=fixed,train_covered=np.average(delta[use]<=r,weights=mass[use]),
            common_scale=ratio,structured_deg2=s,
            structured_covered=np.average(structured[use]<=s,weights=mass[use])))
    return cuts,np.array(radii),fixed,rows,manifest,ratio,np.array(axes)


def inputs(t,window,score,cuts,radii,fixed):
    ready = np.isfinite(score)
    np.testing.assert_array_equal(ready,t>=t[0]+window+HORIZON)
    bins = np.where(ready,np.searchsorted(cuts,score,side='left')+1,0)
    return bins,np.r_[0.,radii][bins],np.where(ready,fixed,0.)


def predict(t,window,a,b,rho,const,structured,baseline):
    shares,g = policy(t,window,a,b)
    np.testing.assert_allclose(shares['E4_C'],baseline,atol=1e-10,rtol=0)
    h = history(t,window,a,b)
    alpha = g['E4_C']
    direct,conditioned = robust(h,alpha,rho)
    _,flat = robust(h,alpha,const)
    _,directional = robust(h,alpha,structured)
    for w in (flat,conditioned,directional):
        assert np.all(abs(w-.5)<=abs(baseline-.5)+1e-10)
    return dict(E1=shares['E1'],E2=shares['E2'],E4_C=baseline,
                E6_D=direct,E6_F=flat,E6_M=conditioned,E6_S=directional),h


def score_fold(held,window,folds,events):
    with np.load(E5/f'trace_{held}.npz') as f:
        t,score = f['ticks'],f['E5_M_score']
        mu,sd = f['mu'],f['sd']
        assert window==f['window_ticks'] and set(f['train_names'])=={NAME,*folds}-{held}
        e5 = {s:f[f'E5_M_core_{s}'] for s in SEEDS}
    cuts,radii,fixed,rows,manifest,ratio,axes = calibrate(held,window,folds,mu,sd)
    bins,rho,const = inputs(t,window,score,cuts,radii,fixed)
    structured = np.r_[0.,axes][bins]
    trace = dict(ticks=t,mmd2=score,motion_bin=bins,rho_deg2=rho,fixed_deg2=const,
                 structured_deg2=structured,common_scale=ratio)
    masks,starts = slices_for(held,t,events)
    name = f'forecast_{held}.npz'
    with np.load(ROOT/'attitude_results'/held/name) as f:
        np.testing.assert_array_equal(t,f['ticks'])
        start = Rotation.from_quat(f['start_xyzw'])
        truth = Rotation.from_quat(f['target_xyzw'])
    results,diagnostics,fit,energy = [],[],[],[]
    for seed in SEEDS:
        with np.load(ROOT/'attitude_leg_modulation_results'/name) as c, \
             np.load(PAPER/f'lstm_{held}_{seed}.npz') as l, \
             np.load(ROOT/'attitude_lstm_shrinkage_results'/f'trace_{held}.npz') as prev:
            for f in (c,l,prev):
                np.testing.assert_array_equal(t,f['ticks'])
            core = Rotation.from_quat(c[f'rolling_xyzw_{seed}'])
            lstm = start*Rotation.from_quat(l['rel_xyzw'])
            base = prev[f'E4_C_core_{seed}']
        a = (truth.inv()*core).as_rotvec(degrees=True)
        b = (truth.inv()*lstm).as_rotvec(degrees=True)
        shares,h = predict(t,window,a,b,rho,const,structured,base)
        for tick in [t[len(t)//2],*starts]:
            # Rebuild both feedback levels after corrupting all unavailable errors.
            changed = b.copy()
            changed[t>=tick] += 20
            alt_base = policy(t,window,a,changed)[0]['E4_C']
            alt,_ = predict(t,window,a,changed,rho,const,structured,alt_base)
            safe = t<=tick+HORIZON
            for m in ['E6_D','E6_F','E6_M','E6_S']:
                np.testing.assert_array_equal(alt[m][safe],shares[m][safe])
        shares['E5_M'] = e5[seed]
        arc = (core.inv()*lstm).as_rotvec()
        sq = {}
        for m,w in shares.items():
            assert np.all((w>=0)&(w<=1))
            pred = core*Rotation.from_rotvec((1-w[:,None])*arc)
            sq[m] = np.rad2deg((pred.inv()*truth).magnitude())**2
            if m.startswith('E6'):
                trace[f'{m}_core_{seed}'] = w
        # Only after the forecasts are fixed do we form held-out 6-origin targets.
        delta = posthoc_difference(t,window,a,b,h)
        actual = scaled_norm(delta,1.)
        directional_shift = scaled_norm(delta,ratio)
        components = decompose(delta)
        trace[f'posthoc_shift_{seed}'] = actual
        for group,mask in masks.items():
            key = dict(held=held,seed=seed,group=group,n=int(mask.sum()))
            results.append(dict(**key,**{m:np.sqrt(sq[m][mask].mean()) for m in METHODS}))
            for m,w in shares.items():
                d = abs(w[mask]-.5)
                diagnostics.append(dict(**key,method=m,core=w[mask].mean(),dev=d.mean(),
                    movement=abs(w[mask]-base[mask]).mean(),near_equal=(d<=.01).mean(),
                    delta_mse_deg2=(sq[m][mask]-sq['E4_C'][mask]).mean()))
        groups = {**masks,**{f'bin_{j}':bins==j for j in range(1,BINS+1)}}
        for group,mask in groups.items():
            ok = mask & np.isfinite(actual)
            if not ok.any():
                continue
            sums = components[ok].sum(axis=0)
            common,cross,contrast = sums/sums.sum()
            energy.append(dict(held=held,seed=seed,group=group,n=int(ok.sum()),
                               common=common,cross=cross,contrast=contrast))
            for m,r,target in [('conditional',rho,actual),('fixed',const,actual),
                               ('structured',structured,directional_shift)]:
                gap = target[ok]-r[ok]
                fit.append(dict(held=held,seed=seed,group=group,kind=m,n=int(ok.sum()),
                    radius=r[ok].mean(),shift=target[ok].mean(),coverage=(gap<=0).mean(),
                    pinball=np.mean(np.maximum(LEVEL*gap,(LEVEL-1)*gap))))
    np.savez_compressed(OUT/f'trace_{held}.npz',**trace)
    return results,diagnostics,fit,rows,manifest,energy


def replay():
    events = pd.read_csv(ROOT/'sensor_contribution_results/events.csv')
    settings = pd.read_csv(ROOT/'dynamic_share_results/settings.csv').set_index('held')
    frames = [[] for _ in range(6)]
    for held,window in settings.ticks.items():
        print('Evaluating',held,flush=True)
        for bucket,items in zip(frames,score_fold(held,window,settings.index,events)):
            bucket.extend(items)
    df,diag,fit,cal,manifest,energy = map(pd.DataFrame,frames)
    splits = pd.read_csv(ROOT/'offline_multiscene_results/splits.csv').query(
        "role=='train'").set_index('record')
    assert len(manifest)==60 and (manifest.last_target<manifest.donor.map(splits.stop_tick)).all()
    old = pd.read_csv(E5/'by_seed.csv')
    keys = ['group','held','seed','n']
    pd.testing.assert_frame_equal(df.set_index(keys)[BASES].sort_index(),
        old.set_index(keys)[BASES].sort_index(),atol=1e-10,rtol=0)
    rec = df.groupby(['group','held','n'],as_index=False)[METHODS].mean()
    summary = rec.groupby('group')[METHODS].mean()
    summary['n'] = rec.groupby('group').n.sum()
    summary['records'] = rec.groupby('group').size()
    for name,table in [('by_seed',df),('by_record',rec),('calibration',cal),('manifest',manifest),
                       ('diagnostics_by_seed',diag),('radius_by_seed',fit),
                       ('decomposition_by_seed',energy)]:
        table.to_csv(OUT/f'{name}.csv',index=False)
    summary.to_csv(OUT/'summary.csv')
    diag.groupby(['group','method'])[['core','dev','movement','near_equal','delta_mse_deg2']].mean().to_csv(
        OUT/'diagnostics.csv')
    stats = fit.groupby(['group','kind'])[['radius','shift','coverage','pinball']].mean()
    stats.to_csv(OUT/'radius_summary.csv')
    energy.groupby('group')[['common','cross','contrast']].mean().to_csv(OUT/'decomposition.csv')
    print(summary.to_string(float_format=lambda f:f'{f:.7f}'))
    print(rec[rec.group.isin(['all','sustained_stair','low_rotation'])].to_string(index=False))
    print(stats.loc[['all','sustained_stair','low_rotation']].to_string())


if __name__=='__main__':
    replay()
