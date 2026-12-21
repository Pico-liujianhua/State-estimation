"""E8: conditional Gaussian relative risk, probability calibration and SO(3) fusion."""
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import ndtr
from scipy.spatial.transform import Rotation

from attitude_relative_risk import (OUT as E7, E5, SEEDS, ROOT, PAPER, EPS, audit, build,
                                    sensors, slices_for, training_parts, actions)

OUT = ROOT/'attitude_gaussian_risk_results'
RIDGE = .01
BASES = ['E1','E5_M','E7_M','E7_S','E7_U']
NEW = ['E7_P','E8_M','E8_U','E8_H','E8_P','E8_G']


def variance_loss(g,v,resid2,mass):
    """Gaussian log-variance block with fixed squared residuals."""
    s = v@g
    scaled = resid2*np.exp(-s)
    value = .5*(mass@(s+scaled)+RIDGE*(g[1:]@g[1:]))
    grad = .5*(v.T@(mass*(1-scaled)))
    grad[1:] += RIDGE*g[1:]
    return value,grad


def normalize(x,mass):
    center = mass@x
    spread = np.sqrt(np.maximum(mass@(x*x)-center**2,1e-12))
    return center,spread


def design(x,center,spread):
    return np.column_stack((np.ones(len(x)),(x-center)/spread))


def fit_gaussian(x,v,y,mass):
    """Alternate exact weighted ridge and convex log-variance fits on training data."""
    np.testing.assert_allclose(mass.sum(),1.,rtol=0,atol=1e-10)
    ym = np.sqrt(mass@(y*y))
    y = y/ym
    xc,xs = normalize(x,mass)
    x = design(x,xc,xs)
    # v[:,0] is the intercept. Log the remaining nonnegative energy features.
    scale = np.maximum(mass@v[:,1:],1e-12)
    v = np.log1p(v[:,1:]/scale)
    vc,vs = normalize(v,mass)
    v = design(v,vc,vs)
    g = np.zeros(v.shape[1])
    log = []
    for _ in range(40):
        precision = mass*np.exp(-(v@g))
        gram = np.zeros((x.shape[1],x.shape[1]))
        for lo in range(0,len(y),8192):
            seg = slice(lo,lo+8192)
            block = x[seg]*np.sqrt(precision[seg,None])
            gram += block.T@block
        gram.flat[::len(gram)+1] += RIDGE
        gram[0,0] -= RIDGE
        beta = np.linalg.solve(gram,x.T@(precision*y))
        resid2 = (x@beta-y)**2
        reg = .5*RIDGE*(beta[1:]@beta[1:])
        if not log:
            log.append(variance_loss(g,v,resid2,mass)[0]+reg)
        opt = minimize(variance_loss,g,args=(v,resid2,mass),jac=True,method='L-BFGS-B',
                       options={'ftol':1.e-12,'gtol':1.e-8,'maxiter':250})
        if not opt.success:
            raise RuntimeError(opt.message)
        g = opt.x
        log.append(opt.fun+reg)
        if log[-1]>log[-2]+1e-9:
            raise RuntimeError('Gaussian objective increased')
        if log[-2]-log[-1]<1e-8:
            break
    else:
        raise RuntimeError('Alternating minimization did not converge')
    model = dict(ym=ym,xc=xc,xs=xs,scale=scale,vc=vc,vs=vs,beta=beta,g=g)
    return model,np.asarray(log)


def predict(model,x,v):
    mu = model['ym']*(design(x,model['xc'],model['xs'])@model['beta'])
    energy = np.log1p(v[:,1:]/model['scale'])
    s = design(energy,model['vc'],model['vs'])@model['g']
    sd = model['ym']*np.exp(.5*s)
    assert np.isfinite(mu).all() and np.isfinite(sd).all() and (sd>0).all()
    return mu,sd


def gaussian_actions(angle,mu,sd):
    """P maps win probability directly to core share. G scales the mean proposal."""
    p = np.where(angle>EPS,ndtr(-mu/sd),.5)
    ref,_ = actions(angle,mu,sd**2,1.)
    return dict(E8_M=ref['E7_M'],E8_U=ref['E7_U'],E8_P=p,
                E8_G=.5+abs(2*p-1)*(ref['E7_M']-.5))


def reliability(p,z):
    """Count, sum of forecasts, sum of events in ten fixed-width bins."""
    ids = np.minimum((p*10).astype(int),9)
    return np.column_stack([np.bincount(ids,weights=w,minlength=10)
                            for w in (None,p,(z<0).astype(float))])


def prob_scores(p,z):
    event = z<0
    bins = reliability(p,z)
    prob_true = np.where(event,p,1.-p)
    confidence = np.maximum(p,1.-p)
    hit = (p>.5)==event
    top = np.argsort(-confidence)[:max(1,len(z)//5)]
    return dict(brier=np.mean((p-event)**2),binary_nll=-np.log(prob_true.clip(1e-15)).mean(),
                ece=abs(bins[:,1]-bins[:,2]).sum()/len(z),hit=hit.mean(),
                mean_conf=confidence.mean(),top_hit=hit[top].mean(),top_conf=confidence[top].mean(),
                mean_p=p.mean(),core_win=event.mean())


def fit_one(held,folds,bounds):
    data,manifest = training_parts(held,folds,bounds)
    parts = [p for record in data.values() for p in record]
    mass = np.concatenate([np.full(len(p.z),1/(len(parts)*len(p.z))) for p in parts])
    x,v,z = [np.concatenate([getattr(p,name) for p in parts]) for name in ('x','v','z')]
    del parts,data
    model,curve = fit_gaussian(x,v,z,mass)
    mu,sd = predict(model,x,v)
    print(held,'steps',len(curve)-1,'objective',curve[[0,-1]],'train sigma (deg)',
          sd.min(),sd.max(),flush=True)
    assert np.isfinite(curve).all()
    np.savez(OUT/f'model_{held}.npz',**model,objective=curve,donors=np.array([n for n in folds if n!=held]),
             ridge=RIDGE,fixed_sd=np.sqrt(mass@((z-mu)**2)))
    return manifest


def fit_all():
    OUT.mkdir(exist_ok=True)
    folds = pd.read_csv(ROOT/'dynamic_share_results/settings.csv').held.tolist()
    bounds = pd.read_csv(ROOT/'offline_multiscene_results/splits.csv').query(
        "role=='train'").set_index('record')
    manifest = pd.DataFrame([r for held in folds for r in fit_one(held,folds,bounds)])
    pd.testing.assert_frame_equal(manifest,pd.read_csv(E7/'manifest.csv'))
    manifest.to_csv(OUT/'manifest.csv',index=False)


def replay():
    events = pd.read_csv(ROOT/'sensor_contribution_results/events.csv')
    priors = pd.read_csv(E7/'by_seed.csv').set_index(['held','seed','group'])
    folds = pd.read_csv(ROOT/'dynamic_share_results/settings.csv').held.tolist()
    pd.testing.assert_frame_equal(pd.read_csv(OUT/'manifest.csv'),pd.read_csv(E7/'manifest.csv'))
    scores,stats,binned,diagnostics,severity = [],[],[],[],[]
    for held in folds:
        with np.load(OUT/f'model_{held}.npz') as f:
            assert set(f['donors'])==set(folds)-{held} and f['ridge']==RIDGE
            model = dict(f)
        name = f'forecast_{held}.npz'
        with np.load(ROOT/'attitude_results'/held/name) as ref:
            t = ref['ticks']
            start = Rotation.from_quat(ref['start_xyzw'])
            truth = start.inv()*Rotation.from_quat(ref['target_xyzw'])
        masks,starts = slices_for(held,t,events)
        trace = dict(ticks=t)
        for seed in SEEDS:
            with np.load(ROOT/'attitude_leg_modulation_results'/name) as c, \
                 np.load(PAPER/f'lstm_{held}_{seed}.npz') as l, \
                 np.load(E5/f'trace_{held}.npz') as old, \
                 np.load(E7/f'trace_{held}.npz') as r:
                for f in (c,l,old,r):
                    np.testing.assert_array_equal(t,f['ticks'])
                core = start.inv()*Rotation.from_quat(c[f'rolling_xyzw_{seed}'])
                lstm = Rotation.from_quat(l['rel_xyzw'])
                e5 = old[f'E5_M_core_{seed}']
                e7 = {m:r[f'{m}_core_{seed}'] for m in ['E7_M','E7_S','E7_U']}
                part = build(t,sensors(held),core,lstm,truth)
                np.testing.assert_array_equal(part.angle,r[f'gap_deg_{seed}'])
                np.testing.assert_allclose(2*part.angle*part.z,r[f'posthoc_R_{seed}'],atol=1e-10,rtol=0)
                assert (part.angle>EPS).all() and (part.z!=0.).all()
                mu7 = r[f'pred_R_{seed}']/(2*part.angle)
                sd7 = r[f'sd_R_{seed}']/(2*part.angle)
            if seed==SEEDS[0]:
                audit(t,sensors(held),core,lstm,truth,part,starts)
            mu,sd = predict(model,part.x,part.v)
            shares = gaussian_actions(part.angle,mu,sd)
            fixed = np.full_like(sd,float(model['fixed_sd']))
            shares['E8_H'] = ndtr(-mu/fixed)
            shares['E7_P'] = ndtr(-mu7/sd7)
            np.testing.assert_allclose(gaussian_actions(part.angle,mu7,sd7)['E8_U'],e7['E7_U'],
                                       atol=1e-10,rtol=0)
            trace[f'mu_R_{seed}'] = 2*part.angle*mu
            trace[f'sd_R_{seed}'] = 2*part.angle*sd
            trace[f'gap_deg_{seed}'] = part.angle
            trace[f'posthoc_R_{seed}'] = 2*part.angle*part.z
            arc = (lstm.inv()*core).as_rotvec()
            errors = {}
            for m,w in dict(E1=np.full(len(t),.5),E5_M=e5,**e7,**shares).items():
                assert np.all((w>=0)&(w<=1))
                if m in NEW:
                    trace[f'{m}_core_{seed}'] = w
                pred = lstm*Rotation.from_rotvec(w[:,None]*arc)
                errors[m] = np.rad2deg((pred.inv()*truth).magnitude())**2
            for group,mask in masks.items():
                key = dict(held=held,seed=seed,group=group,n=int(mask.sum()))
                rmse = {m:np.sqrt(v[mask].mean()) for m,v in errors.items()}
                ref = priors.loc[held,seed,group]
                assert key['n']==ref.n
                for m in BASES:
                    np.testing.assert_allclose(rmse[m],ref[m],atol=1e-10,rtol=0)
                scores.append(dict(**key,**rmse))
                z = part.z[mask]
                for m,mean,scale in [('E7_P',mu7,sd7),('E8_H',mu,fixed),('E8_P',mu,sd)]:
                    prob = shares[m][mask]
                    scaled = (z-mean[mask])/scale[mask]
                    stats.append(dict(**key,method=m,**prob_scores(prob,z),
                        z_nll=np.mean(.5*(np.log(2*np.pi)+scaled**2)+np.log(scale[mask])),
                        interval90=np.mean(abs(scaled)<=1.6448536269514722),
                        rms_z=np.sqrt(np.mean((z-mean[mask])**2)),
                        sd_rms=np.sqrt(np.mean(scale[mask]**2))))
                    for i,(n,p_sum,y_sum) in enumerate(reliability(prob,z)):
                        if n>0:
                            binned.append(dict(**key,method=m,bin=i,count=int(n),mass=n/len(z),
                                               p_mass=p_sum/len(z),win_mass=y_sum/len(z)))
                for m,w in shares.items():
                    d = w[mask]-.5
                    delta = (errors[m][mask]-errors['E1'][mask]).mean()
                    linear = np.mean(2*part.angle[mask]*z*d)
                    cost = np.mean((part.angle[mask]*d)**2)
                    diagnostics.append(dict(**key,method=m,mean_core=w[mask].mean(),
                        mean_dev=abs(d).mean(),linear_deg2=linear,cost_deg2=cost,
                        delta_mse_deg2=delta,approx_gap_deg2=delta-linear-cost))
                if group in ['all','sustained_stair','low_rotation']:
                    # Rank by realized loss difference only AFTER committing both
                    # sets of forecasts. No tail labels enter training or inference.
                    ix = np.flatnonzero(mask)
                    risk = 2*part.angle*part.z
                    ranked = ix[np.argsort(-abs(risk[ix]))]
                    split = int(np.ceil(len(ix)*.1))
                    for band,ids in [('largest_10pct',ranked[:split]),('remaining',ranked[split:])]:
                        for m,w in [('E7_U',e7['E7_U']),('E7_S',e7['E7_S']),('E8_P',shares['E8_P'])]:
                            advantage = errors[m][ids]-errors['E1'][ids]
                            severity.append(dict(**key,band=band,method=m,count=len(ids),
                                hit=np.mean((w[ids]-.5)*risk[ids]<0),
                                dev=np.mean(abs(w[ids]-.5)),mean_abs_R=np.mean(abs(risk[ids])),
                                contribution_deg2=advantage.sum()/len(ix)))
        np.savez_compressed(OUT/f'trace_{held}.npz',**trace)

    df = pd.DataFrame(scores)
    rec = df.groupby(['group','held','n'],as_index=False)[BASES+NEW].mean()
    summary = rec.groupby('group')[BASES+NEW].mean()
    summary['n'] = rec.groupby('group').n.sum()
    summary['records'] = rec.groupby('group').size()
    assert len(df)==60 and len(rec)==20
    old = pd.read_csv(E7/'summary.csv').set_index('group')
    cols = BASES+['n','records']
    pd.testing.assert_frame_equal(summary[cols],old[cols],atol=1e-10,rtol=0)
    df.to_csv(OUT/'by_seed.csv',index=False)
    rec.to_csv(OUT/'by_record.csv',index=False)
    summary.to_csv(OUT/'summary.csv')
    tail = pd.DataFrame(severity)
    tail.to_csv(OUT/'severity_by_seed.csv',index=False)
    tail.groupby(['group','band','method'])[['hit','dev','mean_abs_R','contribution_deg2']].mean().to_csv(
        OUT/'severity.csv')
    for name,rows in [('probability',stats),('diagnostics',diagnostics)]:
        frame = pd.DataFrame(rows)
        frame.to_csv(OUT/f'{name}_by_seed.csv',index=False)
        frame.drop(columns=['held','seed','n']).groupby(['group','method']).mean().to_csv(
            OUT/f'{name}.csv')
    bins = pd.DataFrame(binned)
    bins.to_csv(OUT/'reliability_by_seed.csv',index=False)
    agg = bins.groupby(['group','method','bin'])[['count','mass','p_mass','win_mass']].sum()
    agg['predicted'] = agg.p_mass/agg.mass
    agg['observed'] = agg.win_mass/agg.mass
    agg['mass'] /= agg.groupby(level=['group','method']).mass.transform('sum')
    agg[['count','mass','predicted','observed']].to_csv(OUT/'reliability.csv')
    print(summary.to_string(float_format=lambda v:f'{v:.7f}'))
    print(rec[rec.group.isin(['all','sustained_stair','low_rotation'])].to_string(index=False))


if __name__=='__main__':
    fit_all()
    replay()
