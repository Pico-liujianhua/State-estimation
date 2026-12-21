"""Matched 200 ms history, 50 ms ahead TCN/GRU comparison on staircase_scene_1."""
import os
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from multiprocessing import get_context

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn.utils.parametrizations import weight_norm

from experiment import SEEDS, fit_direct
from history_lengths import INPUTS, OUT as GRU_OUT, build_sets
from protocol import ROOT, scores

OUT = ROOT / 'tcn_results'
FRAMES = 20


class ResidualBlock(nn.Module):
    def __init__(self, in_channels, width, dilation):
        super().__init__()
        layers = []
        for channels in (in_channels, width):
            layers.extend([
                nn.ConstantPad1d((2 * dilation, 0), 0),
                weight_norm(nn.Conv1d(channels, width, 3, dilation=dilation)),
                nn.ReLU(),
            ])
        self.convolutions = nn.Sequential(*layers)
        self.skip = nn.Identity() if in_channels == width else nn.Conv1d(in_channels, width, 1)

    def forward(self, x):
        return torch.relu(self.convolutions(x) + self.skip(x))


class TemporalConvNet(nn.Module):
    def __init__(self, input_size=14):
        super().__init__()
        self.blocks = nn.Sequential(ResidualBlock(input_size, 15, 1), ResidualBlock(15, 15, 2),
                                    ResidualBlock(15, 15, 4))
        self.readout = nn.Linear(15, 3)

    def forward(self, x):
        return self.readout(self.blocks(x.transpose(1, 2))[:, :, -1])


def fit(task):
    inputs, seed = task
    train, val = datasets['train'], datasets['val']
    return fit_direct(inputs, seed, train['z'], train['y'], val['z'], val['y'],
                      OUT / f'{inputs}_{seed}.pt', TemporalConvNet, TemporalConvNet.forward)


def evaluate(test, tasks):
    x = torch.from_numpy(test['z'])
    groups = {'all': test['t'] >= 0, 'stair': test['stair'], 'after190': test['t'] >= 190}
    records = dict(t=test['t'], target=test['y'], stair=test['stair'])
    rows = []
    with np.load(GRU_OUT / 'predictions.npz') as reference, torch.inference_mode():
        for field, values in records.items():
            np.testing.assert_array_equal(values, reference[field])
        for inputs, seed in tasks:
            key = f'{inputs}_{seed}'
            state = torch.load(OUT / f'{key}.pt', weights_only=True)
            model = TemporalConvNet().eval()
            model.load_state_dict(state['weights'])
            records[key] = torch.cat([model(chunk * state['mask']) for chunk in x.split(512)]).numpy()
            forecasts = {'GRU': reference[f'200_{key}'], 'TCN': records[key]}
            for name, forecast in forecasts.items():
                error = forecast.astype(float) - test['y']
                for group, mask in groups.items():
                    rows.append(dict(model=name, inputs=inputs, seed=seed, group=group,
                                     **scores(error[mask])))
    np.savez_compressed(OUT / 'predictions.npz', **records)
    metrics = pd.DataFrame(rows)
    metrics.to_csv(OUT / 'metrics.csv', index=False)
    return metrics


def main():
    global datasets
    OUT.mkdir(exist_ok=True)
    datasets, mu, sd = build_sets()
    with np.load(GRU_OUT / 'scale.npz') as scale:
        np.testing.assert_array_equal(mu, scale['mu'])
        np.testing.assert_array_equal(sd, scale['sd'])
    for part in datasets.values():
        part['z'] = np.ascontiguousarray(part['z'][:, -FRAMES:])
        del part['x']
    tasks = list(product(INPUTS, SEEDS))
    with ProcessPoolExecutor(max_workers=min(len(tasks), len(os.sched_getaffinity(0))),
                             mp_context=get_context('fork')) as pool:
        logs = [row for run in pool.map(fit, tasks) for row in run]
    epochs = pd.DataFrame(logs, columns=['inputs', 'seed', 'epoch', 'val_rmse'])
    epochs.to_csv(OUT / 'epochs.csv', index=False)
    metrics = evaluate(datasets['test'], tasks)
    summary = metrics.groupby(['model', 'inputs', 'group']).rmse.mean().unstack()
    gru_epochs = pd.read_csv(GRU_OUT / 'epochs.csv').query('ms == 200')
    for name, log in [('TCN', epochs), ('GRU', gru_epochs)]:
        val = log.groupby(['inputs', 'seed']).val_rmse.min().groupby('inputs').mean()
        for inputs in INPUTS:
            summary.loc[(name, inputs), 'validation'] = val[inputs]
    summary.to_csv(OUT / 'summary.csv')
    print(summary.to_string(), flush=True)


if __name__ == '__main__':
    main()
