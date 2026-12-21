"""E7: estimate signed relative risk and uncertainty on paired cross-fitted forecasts."""
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.optimize import nnls
from scipy.spatial.transform import Rotation

from attitude_dro import CORE, OUT as E6
from attitude_lstm_error_fusion import HORIZON, PAPER, ROOT, SEEDS, dot, slices_for
from attitude_motion_shrinkage import OUT as E5, sensors
from protocol import NAME

OUT = ROOT/'attitude_relative_risk_results'
METHODS = ['E1','E2','E4_C','E5_M','E7_M','E7_F','E7_S','E7_U']
EPS = 1.e-8  # indistinguishable predictions in degrees


@dataclass
class Part:
    x: np.ndarray
    v: np.ndarray
    angle: np.ndarray
    z: np.ndarray


@dataclass
class RiskInputs:
    """Unexpanded covariates. z is an offline target, never a current input."""
    direction: np.ndarray
    body: np.ndarray
    extra: np.ndarray
    v: np.ndarray
    angle: np.ndarray
    z: np.ndarray


def delayed_mean(t,y,width):
    due = t+HORIZON
    lo = np.searchsorted(due,t-width)
    hi = np.searchsorted(due,t)
    prefix = np.vstack((np.zeros(y.shape[1]),y.cumsum(axis=0)))
    return (prefix[hi]-prefix[lo])/np.maximum(hi-lo,1)[:,None]


def risk_inputs(t,x,core,lstm,truth):
    """All rotations refer to the starting body frame. Only delayed targets enter X."""
    assert t[0]>=19 and np.all(np.diff(t)>0)
    frame = x[t[:,None]+np.arange(-19,1),:12].astype(float)
    blocks = frame.reshape(len(t),4,5,12).mean(axis=2)
    ca,lb = core.as_rotvec(degrees=True),lstm.as_rotvec(degrees=True)
    midpoint = .5*(ca+lb)
    gap = ca-lb
    norm = np.linalg.norm(gap,axis=1)
    direction = np.divide(gap,norm[:,None],out=np.zeros_like(gap),where=norm[:,None]>EPS)
    angle = np.rad2deg((lstm.inv()*core).magnitude())
    # R = 2*angle*z. Defining the label this way keeps its sign and uses exact
    # geodesic errors even though the fusion objective is a local quadratic.
    sq_a = np.rad2deg((truth.inv()*core).magnitude())**2
    sq_b = np.rad2deg((truth.inv()*lstm).magnitude())**2
    z = np.divide(sq_a-sq_b,2*angle,out=np.zeros_like(angle),where=angle>EPS)
    err = midpoint-truth.as_rotvec(degrees=True)
    prev = np.column_stack((err,z,dot(err,err),z*z))
    past = [delayed_mean(t,prev,width) for width in (1,5,20,100)]

    # Projection of a linear 3D residual model onto the direction of disagreement.
    gyro = np.rad2deg(.05*frame[:,-1,:3])
    body = np.column_stack((np.ones(len(t)),blocks.reshape(len(t),-1),frame[:,-1],
                            midpoint,gap,gyro-midpoint,*[p[:,:3] for p in past]))
    extra = np.column_stack((angle,*[p[:,3] for p in past]))
    # Nonnegative energy features for conditional residual variance.
    def power(y):
        return np.mean(y*y,axis=(1,2))
    a = frame[:,:,3:6]
    var = np.column_stack((np.ones(len(t)),angle**2,dot(midpoint,midpoint),
        dot(gyro-midpoint,gyro-midpoint),power(frame[:,:,:3]),power(np.diff(frame[:,:,:3],axis=1)),
        power(a-a.mean(axis=1,keepdims=True)),power(np.diff(frame[:,:,6:9],axis=1)),
        power(np.diff(frame[:,:,9:12],axis=1)),*[p[:,4:] for p in past]))
    assert all(np.isfinite(a).all() for a in (body,direction,extra,var,z))
    return RiskInputs(direction,body,extra,var,angle,z)


def build(t,x,core,lstm,truth):
    inputs = risk_inputs(t,x,core,lstm,truth)
    projected = (inputs.direction[:,:,None]*inputs.body[:,None,:]).reshape(len(t),-1)
    feats = np.column_stack((projected,inputs.extra))
    return Part(feats,inputs.v,inputs.angle,inputs.z)


def moments(x,y):
    stacked = np.column_stack((np.ones(len(x)),x,y))
    return (stacked.T@stacked)/len(x)


def ridge(stats,penalty=.01):
    """One equally weighted Gram matrix per record, normalized feature penalty."""
    gram = stats[:-1,:-1].copy()
    scale2 = np.maximum(np.diag(gram)-gram[:,0]**2,1e-12)
    scale2[0] = 0.
    return np.linalg.solve(gram+penalty*np.diag(scale2),stats[:-1,-1])


def variance_model(stats):
    # stats includes the NNLS constant already. Solve the small equivalent system.
    gram = stats[:-1,:-1]
    sd = np.sqrt(np.diag(gram)).clip(1e-10)
    chol = np.linalg.cholesky(gram/np.outer(sd,sd)+1e-10*np.eye(len(sd)))
    return nnls(chol.T,np.linalg.solve(chol,stats[:-1,-1]/sd))[0]/sd


def fixed_fraction(linear,cost):
    return np.clip(-linear/(2*cost),0.,1.) if cost>1e-12 else 0.


def actions(angle,mu,var,fixed):
    """Mean optimum, a donor-fitted constant, and Cantelli-based retention."""
    d = np.clip(np.divide(-mu,angle,out=np.zeros_like(mu),where=angle>EPS),-.5,.5)
    c = np.divide(mu**2,mu**2+var,out=np.zeros_like(mu),where=mu**2+var>1e-15)
    return {'E7_M':.5+d,'E7_F':.5+fixed*d,'E7_U':.5+c*d},c


def training_parts(held,folds,bounds):
    """Build paired inner predictions with both the outer and donor record excluded."""
    data,log = {},[]
    for donor in folds:
        if donor==held:
            continue
        with np.load(ROOT/'attitude_results'/f'orientation_{donor}.npz') as f:
            q = Rotation.from_quat(f['xyzw'])
        donor_parts = []
        for seed in SEEDS:
            filename = f'{held}_{donor}_{seed}.npz'
            with np.load(CORE/filename) as c, np.load(E6/'reference'/filename) as l:
                for f in (c,l):
                    assert set(f['fit_names'])=={NAME,*folds}-{held,donor}
                    assert (str(f['outer']),str(f['donor']),int(f['seed']))==(held,donor,seed)
                np.testing.assert_array_equal(c['ticks'],l['ticks'])
                t = c['ticks']
                row = bounds.loc[donor]
                assert (t[0],t[-1],len(t))==(row.first_origin,row.last_origin,row.n)
                assert t[-1]+HORIZON<row.stop_tick and t[0]-19>=row.first_tick
                core = Rotation.from_rotvec(.05*c['rate'])
                lstm = Rotation.from_rotvec(.05*l['rate'])
                truth = q[t].inv()*q[t+HORIZON]
                p = build(t,sensors(donor),core,lstm,truth)
                donor_parts.append(p)
                log.append(dict(held=held,donor=donor,seed=seed,n=len(t),training=','.join(l['fit_names']),
                                first_tick=t[0],last_target=t[-1]+HORIZON))
        data[donor] = donor_parts
    assert len(data)==4 and held not in data
    return data,log


def fit(held,folds,bounds):
    """Refit only the lightweight combiner, with equal donor and seed masses."""
    data,log = training_parts(held,folds,bounds)
    stats = {donor:np.mean([moments(p.x,p.z) for p in parts],axis=0)
             for donor,parts in data.items()}
    mean_model = ridge(np.mean(list(stats.values()),axis=0))
    variance_stats,terms = [],[]
    for donor,parts in data.items():
        # Leave all three seeds of the same calibration record out together.
        local = ridge(np.mean([s for n,s in stats.items() if n!=donor],axis=0))
        for p in parts:
            mu = local[0]+p.x@local[1:]
            stacked = np.column_stack((p.v,(p.z-mu)**2))
            variance_stats.append((stacked.T@stacked)/len(p.z))
            d = actions(p.angle,mu,np.zeros_like(mu),1.)[0]['E7_M']-.5
            terms.append((np.mean(2*p.angle*p.z*d),np.mean((p.angle*d)**2)))
    vstats = np.mean(variance_stats,axis=0)
    variance = variance_model(vstats)
    # Held-donor mean square error under the same record/seed weighting as NNLS.
    pooled = vstats[0,-1]
    fixed = fixed_fraction(*np.mean(terms,axis=0))
    np.savez(OUT/f'model_{held}.npz',mean=mean_model,variance=variance,fixed=fixed,pooled=pooled,
             donors=np.array(list(stats)),ridge_penalty=.01)
    return mean_model,variance,fixed,pooled,log


def audit(t,x,core,lstm,truth,part,starts):
    for k in [t[len(t)//2],*starts]:
        altered = truth[:]
        altered[t>=k] = Rotation.identity(int((t>=k).sum()))
        sensors_copy = x.copy()
        sensors_copy[k+HORIZON+1:] += 10.
        other = build(t,sensors_copy,core,lstm,altered)
        safe = t<=k+HORIZON
        for key in ('x','v','angle'):
            np.testing.assert_array_equal(getattr(part,key)[safe],getattr(other,key)[safe])


def direction_stats(z,mu,var,confidence,angle):
    pos,neg = z>0,z<0
    correct = (z*mu>0)
    signal = 2*angle*z
    pred = 2*angle*mu
    return dict(hit=correct.mean(),core_better=neg.mean(),predict_core=(mu<0).mean(),
        balanced=.5*(correct[pos].mean()+correct[neg].mean()) if pos.any() and neg.any() else np.nan,
        mean_conf=confidence.mean(),risk_rmse_deg2=np.sqrt(np.mean((signal-pred)**2)),
        zero_rmse_deg2=np.sqrt(np.mean(signal**2)),
        sd_deg=np.sqrt(var.mean()),resid_rms_deg=np.sqrt(np.mean((mu-z)**2)),
        true_R_deg2=signal.mean(),pred_R_deg2=pred.mean())


def replay():
    OUT.mkdir(exist_ok=True)
    folds = pd.read_csv(ROOT/'dynamic_share_results/settings.csv').held.tolist()
    bounds = pd.read_csv(ROOT/'offline_multiscene_results/splits.csv').query(
        "role=='train'").set_index('record')
    priors = pd.read_csv(E5/'by_seed.csv').set_index(['held','seed','group'])
    events = pd.read_csv(ROOT/'sensor_contribution_results/events.csv')
    results,diagnostics,directions,confidence,manifest,calibration = [],[],[],[],[],[]
    for held in folds:
        coef,vc,fixed,pooled,log = fit(held,folds,bounds)
        manifest.extend(log)
        calibration.append(dict(held=held,fixed_fraction=fixed,constant_var_deg2=pooled,n_features=len(coef)-1,
                                variance_terms=len(vc),variance_nonzero=int((vc>0).sum())))
        print('Fitted',held,'fixed retention',round(fixed,4),flush=True)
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
                 np.load(E5/f'trace_{held}.npz') as old:
                for f in (c,l,old):
                    np.testing.assert_array_equal(t,f['ticks'])
                core = start.inv()*Rotation.from_quat(c[f'rolling_xyzw_{seed}'])
                lstm = Rotation.from_quat(l['rel_xyzw'])
                prior = old[f'E5_M_core_{seed}']
            p = build(t,sensors(held),core,lstm,truth)
            if seed==SEEDS[0]:
                audit(t,sensors(held),core,lstm,truth,p,starts)
            mu = coef[0]+p.x@coef[1:]
            var = p.v@vc
            assert np.all(var>=0) and np.isfinite(mu).all()
            shares,g = actions(p.angle,mu,var,fixed)
            control,constant_g = actions(p.angle,mu,np.full_like(var,pooled),fixed)
            shares['E7_S'] = control['E7_U']
            trace[f'constant_confidence_{seed}'] = constant_g
            trace[f'pred_R_{seed}'] = 2*p.angle*mu
            trace[f'sd_R_{seed}'] = 2*p.angle*np.sqrt(var)
            trace[f'confidence_{seed}'] = g
            trace[f'gap_deg_{seed}'] = p.angle
            trace[f'posthoc_R_{seed}'] = 2*p.angle*p.z
            arc = (lstm.inv()*core).as_rotvec()
            sq = {}
            for m,w in dict(E5_M=prior,E1=np.full(len(t),.5),**shares).items():
                assert np.all((w>=0)&(w<=1))
                pred = lstm*Rotation.from_rotvec(w[:,None]*arc)
                sq[m] = np.rad2deg((pred.inv()*truth).magnitude())**2
                if m in shares:
                    trace[f'{m}_core_{seed}'] = w
            # The same number of interventions in absolute weight, but spread
            # uniformly over each stream. For retrospective attribution only.
            dev = abs(shares['E7_M']-.5)
            same = np.average(g,weights=dev) if dev.sum() else 0.
            flat_w = .5+same*(shares['E7_M']-.5)
            np.testing.assert_allclose(abs(flat_w-.5).sum(),abs(shares['E7_U']-.5).sum(),atol=1e-9)
            flat = np.rad2deg(((lstm*Rotation.from_rotvec(flat_w[:,None]*arc)).inv()*truth).magnitude())**2
            for group,mask in masks.items():
                key = dict(held=held,seed=seed,group=group,n=int(mask.sum()))
                ref = priors.loc[held,seed,group]
                assert key['n']==ref.n
                scores = {m:np.sqrt(errors[mask].mean()) for m,errors in sq.items()}
                for m in ('E5_M','E1'):
                    np.testing.assert_allclose(scores[m],ref[m],atol=1e-10,rtol=0)
                results.append(dict(**key,E2=ref.E2,E4_C=ref.E4_C,**scores))
                y = p.z[mask]
                theta = p.angle[mask]
                directions.append(dict(**key,**direction_stats(y,mu[mask],var[mask],g[mask],theta)))
                for m,w in shares.items():
                    d = w[mask]-.5
                    linear = np.mean(d*2*theta*y)
                    cost = np.mean((d*theta)**2)
                    delta = np.mean(sq[m][mask]-sq['E1'][mask])
                    diagnostics.append(dict(**key,method=m,mean_core=w[mask].mean(),
                        mean_dev=abs(d).mean(),edge_rate=(abs(d)==.5).mean(),linear_deg2=linear,
                        cost_deg2=cost,delta_mse_deg2=delta,approx_gap_deg2=delta-linear-cost,
                        posthoc_flat_rmse=np.sqrt(flat[mask].mean())))
            # Rank bins used only for diagnosing whether high confidence helps.
            for variant,ranking in [('E7_U',g),('E7_S',constant_g)]:
                for i,ids in enumerate(np.array_split(np.argsort(ranking),5)):
                    v = var[ids] if variant=='E7_U' else np.full(len(ids),pooled)
                    confidence.append(dict(held=held,seed=seed,method=variant,quintile=i+1,n=len(ids),
                        **direction_stats(p.z[ids],mu[ids],v,ranking[ids],p.angle[ids]),
                        delta_vs_E1_deg2=np.mean(sq[variant][ids]-sq['E1'][ids]),
                        delta_M_deg2=np.mean(sq['E7_M'][ids]-sq['E1'][ids])))
        np.savez_compressed(OUT/f'trace_{held}.npz',**trace)

    df = pd.DataFrame(results)
    rec = df.groupby(['group','held','n'],as_index=False)[METHODS].mean()
    summary = rec.groupby('group')[METHODS].mean()
    summary['n'] = rec.groupby('group').n.sum()
    summary['records'] = rec.groupby('group').size()
    assert len(df)==60 and len(rec)==20 and len(manifest)==60
    columns = METHODS[:4]+['n','records']
    pd.testing.assert_frame_equal(summary[columns],pd.read_csv(E5/'summary.csv').set_index('group')[columns],
                                  atol=1e-10,rtol=0)
    for name,rows in [('by_seed',df),('by_record',rec),('manifest',manifest),('models',calibration)]:
        pd.DataFrame(rows).to_csv(OUT/f'{name}.csv',index=False)
    summary.to_csv(OUT/'summary.csv')
    for name,rows,keys in [('direction',directions,['group']),('confidence',confidence,['method','quintile']),
                            ('diagnostics',diagnostics,['group','method'])]:
        data = pd.DataFrame(rows)
        data.to_csv(OUT/f'{name}_by_seed.csv',index=False)
        data.drop(columns=['held','seed','n']).groupby(keys).mean().to_csv(OUT/f'{name}.csv')
    print(summary.to_string(float_format=lambda f:f'{f:.7f}'))
    print(rec[rec.group.isin(['all','sustained_stair','low_rotation'])].to_string(index=False))


if __name__=='__main__':
    replay()
