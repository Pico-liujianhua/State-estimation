"""History-length ablation on staircase_scene_1 with a fixed 50 ms forecast."""
import os
from concurrent.futures import ProcessPoolExecutor, as_completed
from itertools import product
from multiprocessing import get_context

import numpy as np
import pandas as pd
import torch

from experiment import SEEDS, fit_gru, net, predict
from horizons import INPUTS, prepare
from protocol import GROUPS, ROOT, scores

LENGTHS = (50, 100, 200, 500, 1000, 2000)
OUT = ROOT / 'history_results'
MODELS = OUT / 'models'


def build_sets():
    sets = prepare(history_frames=max(LENGTHS) // 10, steps=[5])
    # One fixed transform across lengths, fitted on the longest training windows.
    training = sets['train']['x']
    mu = training.mean(axis=(0, 1), dtype=float)
    sd = training.std(axis=(0, 1), dtype=float).clip(1e-6)
    for part in sets.values():
        part['z'] = ((part['x'] - mu) / sd).astype('f')
        part['y'] = part['y'][:, 0]
    return sets, mu, sd


def checkpoint(ms, inputs, seed):
    return MODELS / f'{ms}_{inputs}_{seed}.pt'


def fit_task(task):
    ms, inputs, seed = task
    frames = ms // 10
    train, val = datasets['train'], datasets['val']
    log = fit_gru(inputs, seed, train['z'][:, -frames:], train['y'],
                  val['z'][:, -frames:], val['y'], checkpoint(ms, inputs, seed))
    return [(ms, *row) for row in log]


def evaluate(part, tasks):
    records = dict(t=part['t'], target=part['y'], stair=part['stair'])
    scoring_groups = {'all': np.ones(len(part['t']), dtype=bool),
                      'stair': part['stair'], 'after190': part['t'] >= 190}
    rows = []
    for ms, inputs, seed in tasks:
        state = torch.load(checkpoint(ms, inputs, seed), weights_only=True)
        model = net()
        model.load_state_dict(state['weights'])
        model.eval()
        seq = torch.from_numpy(part['z'][:, -(ms // 10):])
        with torch.inference_mode():
            forecast = torch.cat([predict(model, chunk * state['mask'])
                                  for chunk in seq.split(512)]).numpy()
        records[f'{ms}_{inputs}_{seed}'] = forecast
        err = forecast.astype(float) - part['y']
        for group, mask in scoring_groups.items():
            rows.append(dict(ms=ms, inputs=inputs, seed=seed, group=group, **scores(err[mask])))
    np.savez_compressed(OUT / 'predictions.npz', **records)
    return pd.DataFrame(rows)


def main():
    global datasets
    MODELS.mkdir(exist_ok=True, parents=True)
    datasets, mu, sd = build_sets()
    np.savez(OUT / 'scale.npz', mu=mu, sd=sd)
    for k, d in datasets.items():
        print(k, len(d['t']), 'stair', int(d['stair'].sum()), flush=True)
    tasks = list(product(LENGTHS, INPUTS, SEEDS))
    logs = []
    with ProcessPoolExecutor(max_workers=min(8, len(os.sched_getaffinity(0))),
                             mp_context=get_context('fork')) as pool:
        jobs = {pool.submit(fit_task, job):job for job in reversed(tasks)}
        for i, job in enumerate(as_completed(jobs),1):
            logs.extend(job.result())
            print(i, '/', len(jobs), jobs[job], flush=True)
    epochs = pd.DataFrame(logs, columns=['ms','inputs','seed','epoch','val_rmse'])
    epochs.sort_values(['ms','inputs','seed','epoch']).to_csv(OUT / 'epochs.csv',index=False)
    validation = epochs.groupby(['ms','inputs','seed']).val_rmse.min().groupby(['ms','inputs']).mean().unstack()
    validation.to_csv(OUT / 'validation.csv')
    print('Validation-selected lengths (ms):',validation.idxmin().to_dict(), flush=True)
    metrics = evaluate(datasets['test'], tasks)
    metrics.to_csv(OUT / 'metrics.csv',index=False)
    pairs = metrics.pivot(index=['ms','group','seed'],columns='inputs',values='rmse')
    pairs['delta'] = pairs.I - pairs.IJ
    pairs['gain_pct'] = 100 * pairs.delta / pairs.I
    pairs.to_csv(OUT / 'paired.csv')
    summary = pairs.groupby(['ms','group']).agg(imu=('I','mean'),fusion=('IJ','mean'),
                delta=('delta','mean'),wins=('delta',lambda v:int((v>0).sum())),
                min_gain=('gain_pct','min'),max_gain=('gain_pct','max'))
    summary['gain_pct'] = 100 * summary.delta / summary.imu
    summary.to_csv(OUT / 'summary.csv')
    print(summary.round(5).to_string(),flush=True)


if __name__ == '__main__':
    main()
