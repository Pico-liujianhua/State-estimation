"""E5: reduce E4-C deviations from equal weights under a causal motion shift."""
from functools import lru_cache

import numpy as np
import pandas as pd
from scipy.spatial.transform import Rotation

from attitude_lstm_error_fusion import ROOT, PAPER, SEEDS, HORIZON, slices_for
from attitude_lstm_shrinkage import OUT as E4, policy
from protocol import FEATURES, NAME

OUT = ROOT/'attitude_motion_shrinkage_results'
BASES = ['E1', 'E2', 'E4_C']
GATES = ['E5_I', 'E5_M']
TAIL = .05


def features(x, t):
    """Gyroscope, acceleration, leg angles and backward differences at each origin."""
    if t[0] < 1 or not np.all(np.diff(t) == 1):
        raise ValueError('The banded MMD calculation requires a contiguous 100 Hz grid')
    sample = x[t,:12].astype(float)
    return np.column_stack((sample,100*(sample[:,6:12]-x[t-1,6:12])))


def mmd_scores(z, window):
    """Two RBF kernel MMD² V-statistics, computed by lag diagonals in O(n*window).

    For index i compare i-4..i with i-5-window..i-6 (matured origins).
    Column 0 uses IMU, column 1 gives gyro, accelerometer, and joints 1/3 each.
    """
    n = len(z)
    h = HORIZON
    first = window+h
    result = np.full((n,2), np.nan)
    if n <= first:
        return result
    # Diagonal entries are 1. Per-lag cumulative sums add off-diagonal pairs.
    sizes = (h,window)
    within = {r:np.full((n,2),float(r)) for r in set(sizes)}
    cross = np.zeros((n-first,2))
    for lag in range(1,first+1):
        diff = z[lag:]-z[:-lag]
        imu, joint = diff[:,:6], diff[:,6:]
        di = np.einsum('ij,ij->i',imu,imu)/6
        dj = np.einsum('ij,ij->i',joint,joint)/12
        kernel = np.exp(-.5*np.column_stack((di,(2*di+dj)/3)))
        prefix = np.vstack((np.zeros(2),kernel.cumsum(axis=0)))
        for size, totals in within.items():
            if lag < size:
                span = size-lag
                totals[size-1:] += 2*(prefix[span:]-prefix[:-span])
        # Recent offset u pairs with historical offsets h+1..h+window.
        for u in range(max(0,h+1-lag), min(h,first+1-lag)):
            cross += kernel[first-u-lag:n-u-lag]
    result[first:] = (within[h][first:]/h**2 + within[window][window-1:n-h-1]/window**2
                      - 2*cross/(h*window))
    if not np.isfinite(result[first:]).all() or result[first:].min() < -1e-8:
        raise ValueError('Invalid MMD scores')
    return np.maximum(result, 0.)


def tail_gate(scores, donors):
    """One vote per donor record, g=1 in the lower 95%, decreasing to 0 above."""
    survival = np.mean([1.-np.searchsorted(np.sort(v),scores,side='right')/len(v)
                        for v in donors],axis=0)
    return np.where(np.isnan(scores), 1., np.minimum(1.,survival/TAIL))


def attenuate(w, gate):
    return np.where(gate == 1., w, .5+gate*(w-.5))


@lru_cache(None)
def sensors(name):
    with np.load(ROOT/'cache'/f'{name}.npz') as f:
        np.testing.assert_array_equal(f['features'], FEATURES)
        assert f['ok'].all() and np.all(np.diff(f['grid'])==10_000_000)
        for key in ('imu_ns','joint_ns'):
            assert np.all(f[key] <= f['grid'])
        return f['x'][:,:12]


def calibrate(held, window, t, train, starts):
    """Only donor training intervals determine channel scales and score ranks."""
    donors = {}
    for name, row in train.drop(index=held).iterrows():
        origins = np.arange(row.first_origin, row.last_origin+1)
        assert len(origins)==row.n and origins[0]-1 >= row.first_tick
        assert origins[-1]+HORIZON < row.stop_tick
        donors[name] = features(sensors(name),origins)
    assert held not in donors and NAME in donors and len(donors)==5
    mu = np.mean([v.mean(axis=0) for v in donors.values()],axis=0)
    sd = np.sqrt(np.mean([((v-mu)**2).mean(axis=0) for v in donors.values()],axis=0))
    assert np.all(sd>1e-9)
    valid = window+HORIZON
    bank = [mmd_scores((v-mu)/sd,window)[valid:] for v in donors.values()]
    x = sensors(held)
    z = (features(x,t)-mu)/sd
    scores = mmd_scores(z,window)
    # Perturb all observations after the end of each blind interval, then
    # recompute locally including the complete preceding feedback window.
    for k in [t[len(t)//2], *starts]:
        ix = np.searchsorted(t,k)
        part = t[ix-valid:ix+HORIZON+3]
        shifted = x.copy()
        shifted[k+HORIZON+1:] += 10
        replay = mmd_scores((features(shifted,part)-mu)/sd,window)
        np.testing.assert_allclose(replay[valid:valid+HORIZON+1],
            scores[ix:ix+HORIZON+1],atol=1e-9,rtol=0)
    gates, rows = {}, []
    saved = dict(ticks=t,mu=mu,sd=sd,window_ticks=window,train_names=np.array(list(donors)))
    for j,key in enumerate(GATES):
        parts = [v[:,j] for v in bank]
        gate = tail_gate(scores[:,j],parts)
        gates[key] = gate
        saved[f'{key}_score'] = scores[:,j]
        saved[f'{key}_gate'] = gate
        # Save the empirical upper tail and its record-balanced survival function.
        values = np.unique(np.concatenate(parts))
        survival = tail_gate(values,parts)*TAIL
        mask = survival < TAIL
        saved[f'{key}_tail'] = np.column_stack((values[mask],survival[mask]))
        rows.append(dict(held=held,method=key,history_ticks=window,donors=','.join(donors),
                         calibration_n=sum(map(len,parts)),first_attenuated_score=values[mask][0],
                         train_active=np.mean([(tail_gate(p,parts)<1).mean() for p in parts]),
                         test_active=(gate<1).mean(),test_mean_gate=gate.mean()))
    return gates,rows,saved


def score_record(held, window, t, gates, masks, prior, trace):
    name = f'forecast_{held}.npz'
    with np.load(ROOT/'attitude_results'/held/name) as ref:
        np.testing.assert_array_equal(t,ref['ticks'])
        start = Rotation.from_quat(ref['start_xyzw'])
        truth = Rotation.from_quat(ref['target_xyzw'])
    scores, details = [], []
    for seed in SEEDS:
        with np.load(ROOT/'attitude_leg_modulation_results'/name) as c, \
             np.load(PAPER/f'lstm_{held}_{seed}.npz') as l:
            np.testing.assert_array_equal(t,c['ticks'])
            np.testing.assert_array_equal(t,l['ticks'])
            core = Rotation.from_quat(c[f'rolling_xyzw_{seed}'])
            lstm = start*Rotation.from_quat(l['rel_xyzw'])
        a = (truth.inv()*core).as_rotvec(degrees=True)
        b = (truth.inv()*lstm).as_rotvec(degrees=True)
        shares,_ = policy(t,window,a,b)
        base = shares['E4_C']
        with np.load(E4/f'trace_{held}.npz') as f:
            np.testing.assert_allclose(f[f'E4_C_core_{seed}'],base,rtol=0,atol=1e-12)
        arc = (core.inv()*lstm).as_rotvec()

        def square(w):
            pred = core * Rotation.from_rotvec((1-w[:,None])*arc)
            return np.rad2deg((pred.inv()*truth).magnitude())**2

        sq = {m:square(shares[m]) for m in BASES}
        uniform = {}
        for m,g in gates.items():
            w = attenuate(base,g)
            assert np.all(abs(w-.5)<=abs(base-.5)+1e-12)
            trace[f'{m}_core_{seed}'] = w
            sq[m] = square(w)
            np.testing.assert_array_equal(sq[m][g==1],sq['E4_C'][g==1])
            # Offline diagnostic only. Equal total absolute weight movement
            # toward the midpoint, spread uniformly across this seed/record.
            dev = abs(base-.5)
            same = np.average(g,weights=dev) if dev.sum() else 1.
            w_flat = attenuate(base,same)
            np.testing.assert_allclose(abs(w_flat-base).sum(),abs(w-base).sum(),atol=1e-9)
            uniform[m] = square(w_flat)

        for group,mask in masks.items():
            key = dict(held=held,seed=seed,group=group,n=int(mask.sum()))
            rmse = {m:np.sqrt(v[mask].mean()) for m,v in sq.items()}
            ref = prior.loc[held,seed,group]
            assert key['n']==ref.n
            for m in BASES:
                np.testing.assert_allclose(rmse[m],ref[m],rtol=0,atol=1e-10)
            scores.append(dict(**key,**rmse))
            for m,g in gates.items():
                active = mask & (g<1.)
                w = trace[f'{m}_core_{seed}']
                diff = sq[m][mask]-sq['E4_C'][mask]
                details.append(dict(**key,method=m,active_n=int(active.sum()),
                    active_rate=active.sum()/mask.sum(), mean_gate=g[mask].mean(),
                    base_core=base[mask].mean(),mean_core=w[mask].mean(),
                    movement=abs(w[mask]-base[mask]).mean(),
                    improved_frames=int((diff < -1e-12).sum()),worse_frames=int((diff > 1e-12).sum()),
                    delta_mse_deg2=diff.mean(),posthoc_flat_rmse=np.sqrt(uniform[m][mask].mean()),
                    timing_delta_deg=rmse[m]-np.sqrt(uniform[m][mask].mean())))
    return scores,details


def switch_audit(held, t, events, trace):
    """Use annotations for scoring only. Record first threshold passage, not a detection label."""
    for event in events[events.held==held].itertuples():
        elapsed = t-round(event.start_s*100)
        blind = (elapsed >= 0) & (elapsed <= HORIZON)
        first_s = (elapsed >= 0) & (elapsed < 100)
        for m in GATES:
            active = trace[f'{m}_gate']<1.
            after = elapsed[active & first_s]
            threshold = trace[f'{m}_tail'][0,0]
            peak = trace[f'{m}_score'][blind].max()
            yield dict(held=held,start_s=event.start_s,entered=event.entered_mode,method=m,
                       before_60ms_n=int(active[(elapsed>=-6)&(elapsed<0)].sum()),
                       blind_n=int(active[blind].sum()),peak_blind=peak,threshold=threshold,
                       peak_over_threshold=peak/threshold,first_second_n=len(after),
                       first_in_second_ms=int(10*after[0]) if len(after) else None)


def replay():
    OUT.mkdir(exist_ok=True)
    train = pd.read_csv(ROOT/'offline_multiscene_results/splits.csv').query(
        "role=='train'").set_index('record')
    events = pd.read_csv(ROOT/'sensor_contribution_results/events.csv')
    settings = pd.read_csv(ROOT/'dynamic_share_results/settings.csv').set_index('held')
    prior = pd.read_csv(E4/'by_seed.csv').set_index(['held','seed','group'])
    scores,details,calibration,switches = [],[],[],[]
    for held,window in settings.ticks.items():
        print('Replaying',held,flush=True)
        with np.load(E4/f'trace_{held}.npz') as f:
            t = f['ticks']
            assert window==f['window_ticks']
        masks,starts = slices_for(held,t,events)
        gates,rows,trace = calibrate(held,window,t,train,starts)
        calibration.extend(rows)
        points,info = score_record(held,window,t,gates,masks,prior,trace)
        switches.extend(switch_audit(held,t,events,trace))
        scores.extend(points)
        details.extend(info)
        np.savez_compressed(OUT/f'trace_{held}.npz',**trace)
    df = pd.DataFrame(scores)
    rec = df.groupby(['group','held','n'],as_index=False)[BASES+GATES].mean()
    summary = rec.groupby('group')[BASES+GATES].mean()
    summary['n'] = rec.groupby('group').n.sum()
    summary['records'] = rec.groupby('group').size()
    old = pd.read_csv(E4/'summary.csv').set_index('group')
    cols = BASES+['n','records']
    pd.testing.assert_frame_equal(summary[cols],old[cols],atol=1e-10,rtol=0)
    assert len(df)==60 and len(rec)==20
    df.to_csv(OUT/'by_seed.csv',index=False)
    rec.to_csv(OUT/'by_record.csv',index=False)
    summary.to_csv(OUT/'summary.csv')
    pd.DataFrame(calibration).to_csv(OUT/'calibration.csv',index=False)
    pd.DataFrame(switches).to_csv(OUT/'switches.csv',index=False)
    info = pd.DataFrame(details)
    info.to_csv(OUT/'diagnostics_by_seed.csv',index=False)
    metrics = ['active_rate','mean_gate','base_core','mean_core','movement',
               'delta_mse_deg2','posthoc_flat_rmse','timing_delta_deg']
    diag = info.groupby(['group','method'])[metrics].mean()
    diag.to_csv(OUT/'diagnostics.csv')
    print(summary.to_string(float_format=lambda v:f'{v:.8f}'))
    print(diag.loc[['all','sustained_stair','low_rotation']].to_string())


if __name__ == '__main__':
    replay()
