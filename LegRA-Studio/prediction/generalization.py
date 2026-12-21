"""Whole-record transfer of the locked staircase-1 forecaster, reset at each start."""
from itertools import combinations

import numpy as np
import pandas as pd

from dynamic_blend import OUT as GATE, mix
from experiment import SEEDS
from online_feedback import HORIZON, OUT as ONLINE, fixed_features, prefix_weights, replay
from protocol import FEATURES, NAME, ROOT, scores
from residual_forecast import FRAMES, OUT as RESIDUAL, external_record, ridge_design, scene_one

OUT = ROOT / 'generalization_results'
RECORDS = ('staircase_scene_2', 'mountain', 'rose_garden', 'botanical', 'upstairs1')


def ensure_cache(name):
    path = ROOT / 'cache' / f'{name}.npz'
    if not path.exists():
        from protocol import prepare
        prepare(name)
    with np.load(path) as cache:
        np.testing.assert_array_equal(cache['features'], FEATURES)
        grid = cache['grid']
        np.testing.assert_array_equal(np.diff(grid), 10_000_000)
        for key in ('imu_ns','joint_ns'):
            ages = grid[cache['ok']] - cache[key][cache['ok']]
            assert np.all((ages >= 0) & (ages <= 10_000_000))
        return int(grid[0]), int(grid[-1])


def verify_state(ticks, h, y, base, online, weights, counts, penalty, window):
    # Independently evaluate the online normal equations and gate using only
    # the feedback available at selected forecast times.
    arrivals = ticks + HORIZON
    np.testing.assert_array_equal(counts, np.r_[0, np.searchsorted(arrivals, ticks[:-1], side='right')])
    for i in np.unique(np.r_[0, HORIZON, HORIZON+1, np.linspace(0,len(ticks)-1,12).astype(int)]):
        n = counts[i]
        head = prefix_weights(h[:n], y[:n] - base[:n], penalty)
        np.testing.assert_allclose(base[i] + h[i] @ head, online[i], atol=2e-7)
        recent = (arrivals >= ticks[i]-window) & (arrivals < ticks[i])
        delta = online[recent] - base[recent]
        energy = np.sum(delta**2)
        expected = np.clip(np.sum(delta * (y[recent]-base[recent])) / energy, 0, 1) if energy > 1e-12 else 0.
        np.testing.assert_allclose(weights[i], expected, atol=1e-8)


def main():
    OUT.mkdir(exist_ok=True)
    timestamps = {name: ensure_cache(name) for name in (NAME, *RECORDS)}
    for (a,b), (c,d) in combinations(timestamps.values(), 2):
        assert b < c or d < a
    with np.load(ONLINE/'predictions.npz') as src, np.load(GATE/'predictions.npz') as gate:
        penalty, window, const = float(src['penalty']), int(gate['window_ticks']), float(gate['constant'])
    sets, mu, sd = scene_one()
    sets.update({name: external_record(name, mu, sd) for name in RECORDS})
    with np.load(RESIDUAL/'scale.npz') as scale, np.load(RESIDUAL/'ridge.npz') as ridge:
        np.testing.assert_array_equal(mu, scale['mu'])
        np.testing.assert_array_equal(sd, scale['sd'])
        coef = ridge['weights']
    encoded = {seed: fixed_features(sets, mu, sd, seed, RECORDS) for seed in SEEDS}
    rows = []
    for name in RECORDS:
        part = sets[name]
        t, y = part['t'], part['y']
        ticks = np.rint(t * 100).astype(int)
        with np.load(ROOT/'cache'/f'{name}.npz') as cache:
            valid = np.lib.stride_tricks.sliding_window_view(cache['ok'], FRAMES).all(1)[:-HORIZON]
            np.testing.assert_array_equal(ticks, np.flatnonzero(valid & cache['ok'][FRAMES-1+HORIZON:])+FRAMES-1)
            np.testing.assert_array_equal(y, cache['x'][ticks+HORIZON,:3])
        hold = part['current']
        linear = hold + ridge_design(part) @ coef
        records = dict(t=t, target=y, hold=hold, ridge=linear)
        groups = {'all': t>=0, 'first10': ticks<ticks[0]+1000, 'after10': ticks>=ticks[0]+1000}
        def score(method, seed, pred):
            assert np.isfinite(pred).all()
            for group, mask in groups.items():
                rows.append(dict(record=name, group=group, method=method, seed=seed,
                                 **scores(pred[mask].astype(float) - y[mask])))
        score('hold', 0, hold)
        score('ridge', 0, linear)
        for seed in SEEDS:
            h, base = encoded[seed][name]
            online, counts = replay(ticks, h, base, y, penalty)
            dynamic, w = mix(ticks, base, online, y, window)
            verify_state(ticks,h,y,base,online,w,counts,penalty,window)
            records[f'w_{seed}'] = w
            for method, pred in [('frozen',base), ('online',online), ('dynamic',dynamic),
                                 ('fixed', base + const*(online-base))]:
                score(method, seed, pred)
                records[f'{method}_{seed}'] = pred
        np.savez_compressed(OUT/f'{name}.npz', **records)
    metrics = pd.DataFrame(rows)
    metrics.to_csv(OUT/'metrics.csv', index=False)
    summary = metrics.groupby(['record','group','n','method']).rmse.mean().unstack('method')
    summary.to_csv(OUT/'summary.csv')
    print(summary.xs('all',level='group').to_string(float_format=lambda v: f'{v:.6f}'))
    print(f'RLS penalty={penalty}, gate window={window} ticks, fixed online weight={const:.6f}.')


if __name__ == '__main__':
    main()
