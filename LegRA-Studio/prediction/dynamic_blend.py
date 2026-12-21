"""Causal mixtures of frozen and adapting forecasts for staircase_scene_1."""
from collections import deque

import numpy as np
import pandas as pd

from experiment import SEEDS
from online_feedback import HORIZON, OUT as ONLINE, fixed_features, replay, rmse
from protocol import ROOT
from residual_forecast import scene_one

OUT = ROOT / 'dynamic_results'
WINDOWS = (25, 50, 100, 200, 500, 1000)  # ticks of 10 ms each


def coefficient(cross, energy):
    return float(np.clip(cross / energy, 0., 1.)) if energy > 1e-12 else 0.


def mix(ticks, frozen, online, target, window):
    """Minimize the mixed forecast's past squared error on a trailing window."""
    assert np.all(np.diff(ticks) > 0)
    delta = online - frozen
    weights = np.zeros(len(ticks))
    history = deque()
    next_label = 0
    cross = energy = 0.
    for i, tick in enumerate(ticks):
        # Feedback stamped at the current tick is used from the next forecast on.
        while next_label < i and ticks[next_label] + HORIZON < tick:
            d = delta[next_label]
            error = target[next_label] - frozen[next_label]
            xy, xx = d @ error, d @ d
            history.append((ticks[next_label] + HORIZON, xy, xx))
            cross += xy
            energy += xx
            next_label += 1
        while history and history[0][0] < tick - window:
            _, xy, xx = history.popleft()
            cross -= xy
            energy -= xx
        if not history:
            cross = energy = 0.
        weights[i] = coefficient(cross, energy)
    return frozen + weights[:, None] * delta, weights


def choose(val, forecasts):
    ticks = np.rint(val['t'] * 100).astype(int)
    rows = []
    total_cross = total_energy = 0.
    for seed, (base, online) in forecasts.items():
        d = online - base
        total_cross += np.sum(d * (val['y'] - base))
        total_energy += np.sum(d * d)
        for window in WINDOWS:
            pred, _ = mix(ticks, base, online, val['y'], window)
            rows.append((seed, window, rmse(pred, val['y'])))
    trials = pd.DataFrame(rows, columns=['seed', 'window_ticks', 'rmse'])
    trials.to_csv(OUT / 'validation.csv', index=False)
    window = int(trials.groupby('window_ticks').rmse.mean().idxmin())
    return window, coefficient(total_cross, total_energy)


def main():
    OUT.mkdir(exist_ok=True)
    sets, mu, sd = scene_one()
    val = sets['val']
    penalty = pd.read_csv(ONLINE / 'validation.csv').groupby('penalty').rmse.mean().idxmin()
    forecasts = {}
    for seed in SEEDS:
        h, base = fixed_features(sets, mu, sd, seed)['val']
        online, _ = replay(np.rint(val['t'] * 100).astype(int), h, base, val['y'], penalty)
        forecasts[seed] = base, online
    window, constant = choose(val, forecasts)

    rows = []
    with np.load(ONLINE / 'predictions.npz') as records:
        assert float(records['penalty']) == penalty
        t, y, stair = (records[k] for k in ('t', 'target', 'stair'))
        for key, arr in [('t', t), ('y', y), ('stair', stair)]:
            np.testing.assert_array_equal(sets['test'][key], arr)
        ticks = np.rint(100 * t).astype(int)
        groups = {'all': t >= 0, 'stair': stair, 'after190': t >= 190}
        saved = dict(t=t, target=y, stair=stair, window_ticks=window, constant=constant)
        for seed in SEEDS:
            frozen, online = records[f'frozen_{seed}'], records[f'online_{seed}']
            dynamic, w = mix(ticks, frozen, online, y, window)
            fixed = frozen + constant * (online - frozen)
            saved[f'weight_{seed}'], saved[f'dynamic_{seed}'] = w, dynamic
            for group, mask in groups.items():
                rows.append(dict(seed=seed, group=group, n=int(mask.sum()),
                                 frozen=rmse(frozen[mask], y[mask]), online=rmse(online[mask], y[mask]),
                                 fixed=rmse(fixed[mask], y[mask]), dynamic=rmse(dynamic[mask], y[mask]),
                                 mean_online_weight=w[mask].mean()))
    np.savez_compressed(OUT / 'predictions.npz', **saved)
    metrics = pd.DataFrame(rows)
    metrics.to_csv(OUT / 'metrics.csv', index=False)
    summary = metrics.groupby('group')[['frozen','online','fixed','dynamic','mean_online_weight']].mean()
    summary.to_csv(OUT / 'summary.csv')
    print(f'Window: {window} ticks; fixed online weight: {constant:.5f}')
    print(summary.round(6).to_string())


if __name__ == '__main__':
    main()
