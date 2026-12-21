"""Replay E1/E2/E3 with archived 50 ms forecasts, without training or tuning."""
import numpy as np
import pandas as pd
from scipy.spatial.transform import Rotation

from protocol import ROOT

PAPER = ROOT / 'attitude_paper_comparison_results'
OUT = ROOT / 'attitude_lstm_error_fusion_results'
HORIZON = 5
SEEDS = (11, 23, 47)
METHODS = ['core', 'lstm', 'E1', 'E2', 'E3']


def dot(x, y):
    return np.einsum('ij,ij->i', x, y)


def weights(t, window, a, b):
    """Core share. a,b are paired log errors in the target frame, in degrees."""
    due = t + HORIZON
    lo = np.searchsorted(due, t - window)
    hi = np.searchsorted(due, t)
    count = hi - lo
    moments = np.column_stack((dot(a, a), dot(b, b), dot(a, b)))
    prefix = np.vstack((np.zeros(3), moments.cumsum(axis=0)))
    A, B, C = ((prefix[hi] - prefix[lo]) / np.maximum(count, 1)[:, None]).T

    def share(num, den):
        raw = np.divide(num, den, out=np.full(len(t), .5), where=den > 1e-12)
        return np.clip(raw, 0., 1.)

    return count, share(B, A+B), share(B-C, A+B-2*C)


def check(t, window, a, b, result, starts):
    """Audit delayed feedback by direct slicing and by changing not-yet-known errors."""
    cuts = [0, len(t)//2, *np.searchsorted(t, starts)]
    count, w2, w3 = result
    for cut in cuts:
        disturbed = a.copy()
        disturbed[cut:] += 10.
        safe = t <= t[cut] + HORIZON
        for old, new in zip(result, weights(t, window, disturbed, b)):
            np.testing.assert_array_equal(old[safe], new[safe])
    probes = np.unique(np.r_[np.linspace(0, len(t)-1, 25, dtype=int),
                             np.arange(10), window+HORIZON, window+HORIZON+1,
                             np.add.outer(cuts, np.arange(7)).ravel()])
    for i in probes:
        available = (t + HORIZON >= t[i] - window) & (t + HORIZON < t[i])
        x, y = a[available], b[available]
        assert len(x) == count[i]
        expected = []
        for num, den in ((np.sum(y*y), np.sum(x*x+y*y)),
                         (np.sum(y*(y-x)), np.sum((x-y)**2))):
            expected.append(np.clip(num/den, 0, 1) if den > 1e-12*len(x) else .5)
        np.testing.assert_allclose([w2[i], w3[i]], expected, atol=1e-8, rtol=0)


def slices_for(held, t, events):
    with np.load(ROOT/'attitude_z_share_results'/f'trace_{held}.npz') as f:
        np.testing.assert_array_equal(f['ticks'], t)
        masks = {key: f[key] for key in ('all', 'low_rotation')}
        if 'stair' in f:
            masks['sustained_stair'] = f['stair'] & ~f['switch_1s']
    starts = []
    for event in events[events.held == held].itertuples():
        first = round(100*event.start_s)
        starts.append(first)
        for width in (6, 100):
            mask = (t >= first) & (t < first+width)
            np.testing.assert_array_equal(t[mask], np.arange(first, first+width))
            masks[f'{event.start_s:.2f}s_{event.entered_mode}_{10*width}ms'] = mask
    return masks, starts


def replay():
    OUT.mkdir(exist_ok=True)
    settings = pd.read_csv(ROOT/'dynamic_share_results/settings.csv').set_index('held')
    events = pd.read_csv(ROOT/'sensor_contribution_results/events.csv')
    ref = pd.read_csv(PAPER/'by_seed.csv').set_index(['method','held','seed','group'])
    rows, diagnosis, switches = [], [], []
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
            result = weights(t, window, a, b)
            check(t, window, a, b, result, starts)
            trace['n_feedback'], w2, w3 = result
            trace[f'E2_core_{seed}'], trace[f'E3_core_{seed}'] = w2, w3
            arc = (core.inv()*lstm).as_rotvec()
            preds = {'core': core, 'lstm': lstm}
            for method, w in [('E1', np.full(len(t), .5)), ('E2', w2), ('E3', w3)]:
                preds[method] = core * Rotation.from_rotvec((1-w[:, None])*arc)
            # Independent quaternion midpoint on the same hemisphere.
            q, p = core.as_quat(), lstm.as_quat()
            mid = Rotation.from_quat(q + np.where(dot(q, p)[:, None] < 0, -p, p))
            assert (mid.inv()*preds['E1']).magnitude().max() < 1e-10
            sq = {m: np.rad2deg((y.inv()*truth).magnitude())**2 for m, y in preds.items()}
            for group, mask in masks.items():
                key = dict(held=held, seed=seed, group=group, n=int(mask.sum()))
                scores = {m: np.sqrt(v[mask].mean()) for m, v in sq.items()}
                for method in ('core', 'lstm'):
                    original = ref.loc[(method, held, seed, group)]
                    assert original.n == key['n']
                    np.testing.assert_allclose(scores[method], original.rmse_deg, atol=1e-10, rtol=0)
                rows.append(dict(**key, **scores))
                x, y = a[mask], b[mask]
                if group.endswith('_60ms'):
                    first = t[mask][0]
                    known = (t+HORIZON >= first-window) & (t+HORIZON < first)
                    assert (t[mask]+HORIZON).min() >= t[mask].max()
                    switches.append(dict(**key, history_n=int(known.sum()),
                        history_core=np.sqrt(sq['core'][known].mean()),
                        history_lstm=np.sqrt(sq['lstm'][known].mean()),
                        first_E2=w2[mask][0], first_E3=w3[mask][0],
                        mean_E2=w2[mask].mean(), mean_E3=w3[mask].mean(), **scores))
                for method, w in [('E2', w2[mask]), ('E3', w3[mask])]:
                    d = w - .5
                    linear = (d*(dot(x,x)-dot(y,y))).mean()
                    cost = (d*d*dot(x-y,x-y)).mean()
                    delta = (sq[method][mask]-sq['E1'][mask]).mean()
                    diagnosis.append(dict(**key, method=method, mean_core=w.mean(),
                        mean_abs_dev=np.abs(d).mean(), edge_rate=(np.abs(d)==.5).mean(),
                        cross_deg2=dot(x,y).mean(), linear_deg2=linear, cost_deg2=cost,
                        delta_mse_deg2=delta, approx_gap_deg2=delta-linear-cost))
        np.savez_compressed(OUT/f'trace_{held}.npz', **trace)

    df = pd.DataFrame(rows)
    rec = df.groupby(['group','held','n'], as_index=False)[METHODS].mean()
    summary = rec.groupby('group')[METHODS].mean()
    summary['n'] = rec.groupby('group').n.sum()
    summary['records'] = rec.groupby('group').size()
    assert len(rec) == 20 and len(df) == 60
    for group, n, midpoint in [('all',99591,.365089), ('sustained_stair',10366,.497001),
                                ('low_rotation',18166,.143314)]:
        assert summary.loc[group,'n'] == n
        np.testing.assert_allclose(summary.loc[group,'E1'], midpoint, atol=1e-6, rtol=0)
    df.to_csv(OUT/'by_seed.csv', index=False)
    rec.to_csv(OUT/'by_record.csv', index=False)
    summary.to_csv(OUT/'summary.csv')
    pd.DataFrame(switches).to_csv(OUT/'switch_feedback.csv', index=False)
    diag = pd.DataFrame(diagnosis)
    diag.to_csv(OUT/'diagnostics_by_seed.csv', index=False)
    agg = diag.groupby(['group','method'])[list(diag.columns[5:])].mean()
    agg.to_csv(OUT/'diagnostics.csv')
    print(summary.to_string())
    print(rec[rec.group.isin(['all','sustained_stair','low_rotation'])].to_string(index=False))
    print(agg.loc[['all','sustained_stair','low_rotation']].to_string())


if __name__ == '__main__':
    replay()
