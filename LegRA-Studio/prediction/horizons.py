"""Paired direct forecasts across horizons in staircase_scene_1, on common origins."""
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from multiprocessing import get_context
import os

import numpy as np
import pandas as pd
import torch

from experiment import SEEDS, fit_gru, net, predict
from protocol import NAME, ROOT, SPLIT, scores

HORIZONS = (10, 20, 50, 100, 150, 200, 300, 500)
STEPS = np.array(HORIZONS) // 10
INPUTS = ('I', 'IJ')
OUT = ROOT / 'horizon_results'
MODELS = OUT / 'models'
DIAGNOSTICS = ROOT.parent / 'analysis' / NAME / 'tables' / 'diagnostic.csv'


def prepare(history_frames=50, steps=STEPS):
    """Build common causal origins for the requested history and target offsets."""
    steps = np.asarray(steps, dtype=int)
    assert history_frames > 0 and len(steps) and np.all(steps > 0)
    diagnostic = pd.read_csv(DIAGNOSTICS)
    changes = diagnostic.loc[diagnostic.name == 'controller', ['bag_ns', 'message']]
    sets = {}
    with np.load(ROOT / 'cache' / f'{NAME}.npz') as data:
        values, grid = data['x'], data['grid']
        np.testing.assert_array_equal(np.diff(grid), 10_000_000)
        assert np.all(data['imu_ns'] <= grid) and np.all(data['joint_ns'] <= grid)
        mode = np.full(len(grid), 'unknown', dtype='U12')
        for stamp, message in changes.itertuples(index=False):
            mode[grid >= stamp] = message.split('/')[-1]
        for split, (lo, hi) in SPLIT.items():
            first = np.searchsorted(grid, grid[0] + lo * 10**9)
            stop = np.searchsorted(grid, grid[0] + hi * 10**9)
            origins = np.arange(first + history_frames - 1, stop - max(steps))
            good = data['ok'] & (data['imu_ns'] >= grid[first]) & (data['joint_ns'] >= grid[first])
            history = origins[:, None] + np.arange(1 - history_frames, 1)
            future = origins[:, None] + steps
            usable = good[history].all(1) & good[future].all(1)
            origins, history, future = origins[usable], history[usable], future[usable]
            # Keep each stair origin in stair mode through the longest forecast.
            stair = (mode[origins[:, None] + np.arange(max(steps) + 1)] == 'stair').all(1)
            sets[split] = dict(x=values[history], y=values[future, :3],
                               t=(grid[origins] - grid[0]) / 1e9, stair=stair)
    return sets


def fit_one(task):
    horizon, inputs, seed = task
    column = HORIZONS.index(horizon)
    train, val = datasets['train'], datasets['val']
    rows = fit_gru(inputs, seed, train['z'], train['y'][:, column],
                   val['z'], val['y'][:, column], MODELS / f'{horizon}_{inputs}_{seed}.pt')
    return [(horizon, *row) for row in rows]


def evaluate(test):
    rows = []
    records = dict(t=test['t'], stair=test['stair'], target=test['y'], horizons=HORIZONS)
    groups = {'all': np.ones(len(test['t']), dtype=bool), 'stair': test['stair'],
              'after190': test['t'] >= 190}
    x = torch.from_numpy(test['z'])
    for j, horizon in enumerate(HORIZONS):
        target = test['y'][:, j]
        for inputs, seed in product(INPUTS, SEEDS):
            checkpoint = torch.load(MODELS / f'{horizon}_{inputs}_{seed}.pt', weights_only=True)
            model = net()
            model.load_state_dict(checkpoint['weights'])
            model.eval()
            with torch.inference_mode():
                pred = predict(model, x * checkpoint['mask']).numpy()
            records[f'{horizon}_{inputs}_{seed}'] = pred
            for group, selected in groups.items():
                rows.append(dict(ms=horizon, inputs=inputs, seed=seed, group=group,
                                 **scores(pred[selected].astype(float) - target[selected])))
        for group, selected in groups.items():
            rows.append(dict(ms=horizon, inputs='hold', seed=0, group=group,
                             **scores(test['x'][selected, -1, :3].astype(float) - target[selected])))
    np.savez_compressed(OUT / 'predictions.npz', **records)
    metrics = pd.DataFrame(rows)
    metrics.to_csv(OUT / 'metrics.csv', index=False)
    paired = metrics[metrics.inputs != 'hold'].pivot(index=['ms','group','seed'], columns='inputs', values='rmse')
    paired['delta'] = paired.I - paired.IJ
    paired['gain_pct'] = 100 * paired.delta / paired.I
    paired.to_csv(OUT / 'paired.csv')
    summary = paired.groupby(['ms','group']).agg(imu=('I','mean'), fusion=('IJ','mean'),
        delta=('delta','mean'), min_gain=('gain_pct','min'), max_gain=('gain_pct','max'),
        wins=('delta',lambda s: (s>0).sum()))
    summary['gain_pct'] = 100 * summary.delta / summary.imu
    summary['hold'] = metrics[metrics.inputs == 'hold'].set_index(['ms','group']).rmse
    summary.to_csv(OUT / 'summary.csv')
    print(summary.round(4).to_string(), flush=True)


def main():
    global datasets
    MODELS.mkdir(parents=True, exist_ok=True)
    datasets = prepare()
    train = datasets['train']['x']
    mean = train.mean(axis=(0, 1), dtype=float)
    sd = train.std(axis=(0, 1), dtype=float).clip(1e-6)
    np.savez(OUT / 'scale.npz', mu=mean, sd=sd)
    for split, part in datasets.items():
        part['z'] = ((part['x'] - mean) / sd).astype('f')
        print(split, 'origins', len(part['t']), 'stair', part['stair'].sum(), flush=True)
    jobs = list(product(HORIZONS, INPUTS, SEEDS))
    logs = []
    with ProcessPoolExecutor(max_workers=min(8, len(os.sched_getaffinity(0))),
                             mp_context=get_context('fork')) as pool:
        for i, rows in enumerate(pool.map(fit_one, jobs), 1):
            logs.extend(rows)
            print(f'{i}/{len(jobs)}', jobs[i-1], flush=True)
    pd.DataFrame(logs, columns=['ms','inputs','seed','epoch','val_rmse']).to_csv(OUT / 'epochs.csv',index=False)
    evaluate(datasets['test'])


if __name__ == '__main__':
    main()
