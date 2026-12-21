"""Same-origin 200 ms -> 50 ms baselines for staircase_scene_1."""
import os
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from itertools import product
from multiprocessing import get_context

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import Ridge
from torch import nn

from experiment import SEEDS, fit_direct
from history_lengths import INPUTS
from protocol import GROUPS, ROOT, scores
from residual_forecast import scene_one
from tcn_forecast import FRAMES, TemporalConvNet

OUT = ROOT / 'classic_results'
NEW = ('LSTM', 'DeltaMLP', 'iTransformer')


class LSTM(nn.Module):
    def __init__(self, input_size=14):
        super().__init__()
        self.encoder = nn.LSTM(input_size, 27, batch_first=True)
        self.head = nn.Linear(27, 3)

    def forward(self, x):
        _, (h, _) = self.encoder(x)
        return self.head(h[-1])


class DeltaMLP(nn.Module):
    def __init__(self, mu, sd):
        super().__init__()
        self.register_buffer('mu', torch.tensor(mu[:3], dtype=torch.float32))
        self.register_buffer('sd', torch.tensor(sd[:3], dtype=torch.float32))
        self.delta = nn.Sequential(nn.Flatten(), nn.Linear(14 * FRAMES, 16), nn.ReLU(),
                                   nn.Linear(16, 16), nn.ReLU(), nn.Linear(16, 3))

    def forward(self, x):
        return x[:, -1, :3] * self.sd + self.mu + self.delta(x)


class InvertedTransformer(nn.Module):
    def __init__(self, inputs, mu, sd):
        super().__init__()
        self.columns = GROUPS[inputs]
        self.register_buffer('mu', torch.tensor(mu[:3], dtype=torch.float32))
        self.register_buffer('sd', torch.tensor(sd[:3], dtype=torch.float32))
        self.embedding = nn.Linear(FRAMES, 24)
        self.encoder = nn.TransformerEncoderLayer(24, 4, dim_feedforward=32, dropout=0.,
                                                  activation='gelu', batch_first=True)
        self.norm = nn.LayerNorm(24)
        self.head = nn.Linear(24, 1)

    def forward(self, x):
        # One token per available sensor axis, including only the selected modality.
        history = x[:, :, self.columns].transpose(1, 2)
        mean = history.mean(dim=-1, keepdim=True)
        scale = (history.var(dim=-1, keepdim=True, unbiased=False) + 1e-5).sqrt()
        tokens = self.embedding((history - mean) / scale)
        gyro = self.norm(self.encoder(tokens)[:, :3])
        forecast = self.head(gyro).squeeze(-1) * scale[:, :3, 0] + mean[:, :3, 0]
        return forecast * self.sd + self.mu


def model_for(name, inputs, mu, sd):
    if name == 'LSTM':
        return LSTM()
    if name == 'DeltaMLP':
        return DeltaMLP(mu, sd)
    if name == 'iTransformer':
        return InvertedTransformer(inputs, mu, sd)
    raise ValueError(name)


def forward(model, x):
    return model(x)


def train_one(task):
    name, inputs, seed = task
    train, val = datasets['train'], datasets['val']
    log = fit_direct(inputs, seed, train['z'], train['y'], val['z'], val['y'],
                     OUT / f'{name}_{inputs}_{seed}.pt',
                     partial(model_for, name, inputs, train_mu, train_sd), forward)
    print('finished', name, inputs, seed, flush=True)
    return [(name, *row) for row in log]


def ridge_predictions(sets, inputs):
    def design(part):
        return part['z'][:, :, GROUPS[inputs]].reshape(len(part['t']), -1).astype(float)
    x, v = design(sets['train']), design(sets['val'])
    best = np.inf
    for alpha in (1., 10., 100., 1000., 10000., 100000.):
        model = Ridge(alpha=alpha, solver='cholesky').fit(x, sets['train']['y'])
        loss = np.square(model.predict(v) - sets['val']['y']).mean()
        if loss < best:
            best, selected = loss, model
    np.savez(OUT / f'ridge_{inputs}.npz', coef=selected.coef_, bias=selected.intercept_,
             alpha=selected.alpha)
    return {key: selected.predict(design(sets[key])) for key in ('val', 'test')}


def kalman_weights(order, ratio):
    """Filter basis observations to get the same window weights for every axis."""
    transition = np.eye(order)
    drive = np.ones(order)
    if order == 2:
        transition[0, 1] = 1  # rate is expressed per 10 ms tick
        drive[0] = .5
    noise = ratio * np.outer(drive, drive)
    state = np.zeros((order, FRAMES))
    state[0, 0] = 1
    cov = np.eye(order)
    for j in range(1, FRAMES):
        state = transition @ state
        cov = transition @ cov @ transition.T + noise
        gain = cov[:, 0] / (cov[0, 0] + 1)
        innovation = -state[0].copy()
        innovation[j] += 1
        state += np.outer(gain, innovation)
        cov -= np.outer(gain, cov[0])
    return (np.linalg.matrix_power(transition, 5) @ state)[0]


def kalman_predictions(sets, mu, sd):
    histories = {k: sets[k]['z'][:, :, :3].astype(float) * sd[:3] + mu[:3]
                 for k in ('val', 'test')}
    candidates = []
    for order, ratio in product((1, 2), np.logspace(-6, 2, 9)):
        weights = kalman_weights(order, ratio)
        val = np.einsum('t,ntc->nc', weights, histories['val'])
        candidates.append((np.mean((val - sets['val']['y']) ** 2), order, ratio, weights))
    _, order, ratio, weights = min(candidates, key=lambda row: row[0])
    np.savez(OUT / 'kalman.npz', order=order, ratio=ratio, weights=weights)
    return {k: np.einsum('t,ntc->nc', weights, x) for k, x in histories.items()}


@torch.inference_mode()
def evaluate(sets, mu, sd):
    ridge = {inputs: ridge_predictions(sets, inputs) for inputs in INPUTS}
    kalman = kalman_predictions(sets, mu, sd)
    rows = []
    for split, filename in [('val', 'validation'), ('test', 'test')]:
        part = sets[split]
        groups = {'all': part['t'] >= 0}
        if split == 'test':
            groups.update(stair=part['stair'], after190=part['t'] >= 190)
        forecasts = {('Hold', 'I', 0): part['current'], ('Kalman', 'I', 0): kalman[split]}
        with np.load(ROOT / 'residual_results' / f'{filename}.npz') as prior:
            np.testing.assert_array_equal(prior['t'], part['t'])
            np.testing.assert_array_equal(prior['target'], part['y'])
            for inputs, seed in product(INPUTS, SEEDS):
                for name, prefix in [('GRU', 'direct'), ('DeltaGRU', 'residual')]:
                    forecasts[name, inputs, seed] = prior[f'{prefix}_{inputs}_{seed}']
            for seed in SEEDS:
                forecasts['RidgeDeltaGRUBlend', 'IJ', seed] = prior[f'blend_IJ_{seed}']
            forecasts['DeltaRidge', 'IJ', 0] = prior['ridge_IJ_0']
        for inputs in INPUTS:
            forecasts['Ridge', inputs, 0] = ridge[inputs][split]
        for name, inputs, seed in product((*NEW, 'TCN'), INPUTS, SEEDS):
            if name == 'TCN':
                checkpoint = ROOT / 'tcn_results' / f'{inputs}_{seed}.pt'
                model = TemporalConvNet()
            else:
                checkpoint = OUT / f'{name}_{inputs}_{seed}.pt'
                model = model_for(name, inputs, mu, sd)
            state = torch.load(checkpoint, weights_only=True)
            model.load_state_dict(state['weights'])
            model.eval()
            batches = torch.from_numpy(part['z']).split(512)
            forecasts[name, inputs, seed] = torch.cat([model(x * state['mask']) for x in batches]).numpy()
        for (name, inputs, seed), pred in forecasts.items():
            assert pred.shape == part['y'].shape and np.isfinite(pred).all()
            for group, mask in groups.items():
                rows.append(dict(split=split, group=group, model=name, inputs=inputs, seed=seed,
                                 **scores(pred[mask].astype(float) - part['y'][mask])))
        np.savez_compressed(OUT / f'{split}.npz', t=part['t'], target=part['y'], stair=part['stair'],
                            **{f'{m}_{i}_{s}': p for (m, i, s), p in forecasts.items()})
    metrics = pd.DataFrame(rows)
    metrics.to_csv(OUT / 'metrics.csv', index=False)
    summary = metrics.groupby(['model', 'inputs', 'split', 'group']).rmse.mean().unstack(['split', 'group'])
    summary.columns = ['_'.join(pair) for pair in summary.columns]
    summary.to_csv(OUT / 'summary.csv')
    print(summary.round(5).to_string())


def main():
    global datasets, train_mu, train_sd
    OUT.mkdir(exist_ok=True)
    datasets, train_mu, train_sd = scene_one()
    np.savez(OUT / 'scale.npz', mu=train_mu, sd=train_sd)
    tasks = list(product(NEW, INPUTS, SEEDS))
    with ProcessPoolExecutor(max_workers=min(6, len(os.sched_getaffinity(0))),
                             mp_context=get_context('fork')) as pool:
        logs = [row for run in pool.map(train_one, tasks) for row in run]
    pd.DataFrame(logs, columns=['model', 'inputs', 'seed', 'epoch', 'val_rmse']).to_csv(
        OUT / 'epochs.csv', index=False)
    evaluate(datasets, train_mu, train_sd)


if __name__ == '__main__':
    main()
