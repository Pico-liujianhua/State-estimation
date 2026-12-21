"""Prequential shrinkage of the E3 proposal towards the SO(3) midpoint."""
import numpy as np
import pandas as pd
from scipy.spatial.transform import Rotation

from attitude_lstm_error_fusion import (
    ROOT, OUT as PREVIOUS, PAPER, SEEDS, HORIZON, dot, weights, slices_for,
)

OUT = ROOT / 'attitude_lstm_shrinkage_results'
BASELINES = ['E1', 'E2', 'E3']
VARIANTS = ['E4_F', 'E4_R', 'E4_C']
METHODS = BASELINES + VARIANTS


def policy(t, window, a, b):
    """Return core shares and retention fractions, with strict j+H < k at both levels."""
    _, w2, w3 = weights(t, window, a, b)
    step = w3 - .5
    # Persist the proposal issued at j. Do not refit it on the feedback at k.
    linear = step * (dot(a, a)-dot(b, b))
    cost = step**2 * dot(a-b, a-b)
    prefix = np.vstack((np.zeros(2), np.column_stack((linear, cost)).cumsum(axis=0)))
    due = t + HORIZON
    hi = np.searchsorted(due, t)
    lo = np.searchsorted(due, t-window)

    def retention(totals, count):
        slope, curvature = totals.T
        alpha = np.divide(-slope, 2*curvature, out=np.zeros_like(slope),
                          where=curvature > 1e-12*count)
        return np.clip(alpha, 0., 1.)

    keep = {'E4_F': np.full(len(t), .5),
            'E4_R': retention(prefix[hi]-prefix[lo], hi-lo),
            'E4_C': retention(prefix[hi], hi)}
    shares = {'E1': np.full(len(t), .5), 'E2': w2, 'E3': w3}
    shares.update({key: .5+alpha*step for key, alpha in keep.items()})
    return shares, keep


def audit(t, window, a, b, shares, keep, starts):
    """Changing unreturned labels must not alter either stage of the policy."""
    for tick in (t[0], t[len(t)//2], *starts):
        altered = a.copy()
        altered[t >= tick] += np.array([10., -20., 5.])
        other, gates = policy(t, window, altered, b)
        safe = t <= tick+HORIZON
        for method in METHODS:
            np.testing.assert_array_equal(shares[method][safe], other[method][safe])
        for method in VARIANTS:
            np.testing.assert_array_equal(keep[method][safe], gates[method][safe])
    # Check the equivalent ridge solution even when the E3 proposal was clipped.
    probes = np.unique(np.r_[np.linspace(0, len(t)-1, 24, dtype=int),
                             np.add.outer(np.searchsorted(t, starts), np.arange(7)).ravel()])
    for i in probes:
        recent = (t+HORIZON >= t[i]-window) & (t+HORIZON < t[i])
        if not recent.any():
            continue
        x, y = a[recent], b[recent]
        B, C = dot(y,y).mean(), dot(x,y).mean()
        D = dot(x-y,x-y).mean()
        scale = max(D, abs(B-dot(x,x).mean()))
        for key, alpha in keep.items():
            if alpha[i] == 0 or D <= 1e-12:
                expected = .5
            else:
                penalty = scale / alpha[i] - D
                expected = (B-C+.5*penalty)/(D+penalty)
            np.testing.assert_allclose(shares[key][i], expected, rtol=0, atol=1e-8)


def sensitivity(rec, diag):
    """Post-hoc attribution only. Never used to set weights or select parameters."""
    focus = rec[rec.group.isin(['all', 'low_rotation', 'sustained_stair'])]
    contrast = focus[['group','held']].copy()
    for baseline in ['E1', 'E2', 'E3']:
        delta = focus.E4_C-focus[baseline]
        by_group = delta.groupby(focus.group)
        contrast[f'delta_vs_{baseline}'] = delta
        contrast[f'delta_excluding_record_vs_{baseline}'] = (
            (by_group.transform('sum')-delta)/(by_group.transform('size')-1))
    contrast.to_csv(OUT/'record_sensitivity.csv', index=False)

    # For each seed and record, decompose the mean tangent loss into the part
    # explained by its average retention and the remainder due to time variation.
    full = diag[diag.group == 'all'].set_index(['held','seed','method'])
    e3 = full.xs('E3', level='method')
    attribution = []
    for method in VARIANTS:
        row = full.xs(method, level='method')
        alpha = row.mean_keep
        constant = alpha*e3.linear_deg2 + alpha**2*e3.cost_deg2
        actual = row.linear_deg2 + row.cost_deg2
        variation = actual-constant
        if method == 'E4_F':
            np.testing.assert_allclose(variation, 0., atol=1e-12)
        attribution.append(pd.DataFrame(dict(method=method, mean_keep=alpha,
            mean_level_deg2=constant, time_variation_deg2=variation,
            total_vs_E1_deg2=actual)).reset_index())
    pd.concat(attribution).to_csv(OUT/'retention_decomposition.csv', index=False)


def replay():
    OUT.mkdir(exist_ok=True)
    settings = pd.read_csv(ROOT/'dynamic_share_results/settings.csv').set_index('held')
    events = pd.read_csv(ROOT/'sensor_contribution_results/events.csv')
    ref = pd.read_csv(PREVIOUS/'by_seed.csv').set_index(['held','seed','group'])
    scores, diagnostics = [], []
    for held, window in settings.ticks.items():
        name = f'forecast_{held}.npz'
        with np.load(ROOT/'attitude_results'/held/name) as f:
            t = f['ticks']
            assert np.all(np.diff(t) > 0)
            start = Rotation.from_quat(f['start_xyzw'])
            truth = Rotation.from_quat(f['target_xyzw'])
        masks, starts = slices_for(held, t, events)
        trace = dict(ticks=t, window_ticks=window)
        for seed in SEEDS:
            with np.load(ROOT/'attitude_leg_modulation_results'/name) as f:
                np.testing.assert_array_equal(f['ticks'], t)
                core = Rotation.from_quat(f[f'rolling_xyzw_{seed}'])
            with np.load(PAPER/f'lstm_{held}_{seed}.npz') as f:
                np.testing.assert_array_equal(f['ticks'], t)
                lstm = start * Rotation.from_quat(f['rel_xyzw'])
            a = (truth.inv()*core).as_rotvec(degrees=True)
            b = (truth.inv()*lstm).as_rotvec(degrees=True)
            shares, keep = policy(t, window, a, b)
            audit(t, window, a, b, shares, keep, starts)
            with np.load(PREVIOUS/f'trace_{held}.npz') as prior:
                np.testing.assert_array_equal(t, prior['ticks'])
                assert window == prior['window_ticks']
                for m in ('E2', 'E3'):
                    np.testing.assert_allclose(shares[m], prior[f'{m}_core_{seed}'], atol=1e-12, rtol=0)
            arc = (core.inv()*lstm).as_rotvec()
            sq = {}
            for m, w in shares.items():
                assert np.all((0 <= w) & (w <= 1))
                pred = core * Rotation.from_rotvec((1-w[:, None])*arc)
                sq[m] = np.rad2deg((pred.inv()*truth).magnitude())**2
                if m in VARIANTS:
                    trace[f'{m}_core_{seed}'] = w
                    trace[f'{m}_alpha_{seed}'] = keep[m]
            for group, mask in masks.items():
                key = dict(held=held, seed=seed, group=group, n=int(mask.sum()))
                rmse = {m: np.sqrt(v[mask].mean()) for m,v in sq.items()}
                original = ref.loc[(held,seed,group)]
                assert key['n'] == original.n
                for m in BASELINES:
                    np.testing.assert_allclose(rmse[m], original[m], atol=1e-10, rtol=0)
                scores.append(dict(**key, **rmse))
                x, y = a[mask], b[mask]
                for m in ['E3', *VARIANTS]:
                    w = shares[m][mask]
                    alpha = keep[m][mask] if m in keep else np.ones(len(w))
                    d = w-.5
                    linear = (d*(dot(x,x)-dot(y,y))).mean()
                    cost = (d*d*dot(x-y,x-y)).mean()
                    change = (sq[m][mask]-sq['E1'][mask]).mean()
                    diagnostics.append(dict(**key, method=m, mean_core=w.mean(),
                        mean_abs_dev=np.abs(d).mean(), mean_keep=alpha.mean(),
                        no_step=(alpha==0.).mean(), full_step=(alpha==1.).mean(),
                        edge_rate=(np.abs(d)==.5).mean(), linear_deg2=linear,
                        cost_deg2=cost, delta_mse_deg2=change, gap_deg2=change-linear-cost))
        np.savez_compressed(OUT/f'trace_{held}.npz', **trace)

    df = pd.DataFrame(scores)
    rec = df.groupby(['group','held','n'], as_index=False)[METHODS].mean()
    summary = rec.groupby('group')[METHODS].mean()
    summary['n'] = rec.groupby('group').n.sum()
    summary['records'] = rec.groupby('group').size()
    old = pd.read_csv(PREVIOUS/'summary.csv').set_index('group')
    pd.testing.assert_frame_equal(summary[BASELINES+['n','records']], old[BASELINES+['n','records']],
                                  atol=1e-10, rtol=0)
    assert len(df) == 60 and len(rec) == 20
    df.to_csv(OUT/'by_seed.csv', index=False)
    rec.to_csv(OUT/'by_record.csv', index=False)
    summary.to_csv(OUT/'summary.csv')
    diag = pd.DataFrame(diagnostics)
    diag.to_csv(OUT/'diagnostics_by_seed.csv', index=False)
    metrics = [c for c in diag if c not in ('group','method','seed','held','n')]
    agg = diag.groupby(['group','method'])[metrics].mean()
    agg.to_csv(OUT/'diagnostics.csv')
    sensitivity(rec, diag)
    print(summary.to_string())
    main = ['all', 'sustained_stair', 'low_rotation']
    print(rec[rec.group.isin(main)].to_string(index=False))
    print(agg.loc[main].to_string())


if __name__ == '__main__':
    replay()
