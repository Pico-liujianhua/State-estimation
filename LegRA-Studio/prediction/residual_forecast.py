"""Paired 50 ms gyro forecasts with 200 ms of history across three recordings."""

import numpy as np
import pandas as pd
import torch

from experiment import SEEDS, fit_gru, net, predict
from history_lengths import build_sets, checkpoint
from protocol import GROUPS, ROOT, scores

OUT = ROOT / 'residual_results'
FRAMES = 20
STEPS = 5
EXTERNAL = ('staircase_scene_2', 'mountain')


def external_record(name, scale_mean, scale_std):
    with np.load(ROOT / 'cache' / f'{name}.npz') as cache:
        x, grid = cache['x'], cache['grid']
        np.testing.assert_array_equal(np.diff(grid), 10_000_000)
        assert (cache['imu_ns'] <= grid).all() and (cache['joint_ns'] <= grid).all()
        origins = np.arange(FRAMES - 1, len(x) - STEPS)
        history = origins[:, None] + np.arange(1 - FRAMES, 1)
        accepted = cache['ok'][history].all(1) & cache['ok'][origins + STEPS]
        origins, history = origins[accepted], history[accepted]
        return dict(t=(grid[origins] - grid[0]) / 1e9,
                    z=((x[history] - scale_mean) / scale_std).astype('f'),
                    current=x[origins, :3], y=x[origins + STEPS, :3])


def scene_one():
    sets, mu, sd = build_sets()
    for part in sets.values():
        part['current'] = part.pop('x')[:, -1, :3].copy()
        part['z'] = part['z'][:, -FRAMES:].copy()
    return sets, mu, sd


def residual(part):
    return part['y'] - part['current']


def ridge_design(part):
    features = part['z'][:, :, GROUPS['IJ']].reshape(len(part['t']), -1)
    return np.c_[features, np.ones(len(features))]


def fit_ridge(train, val):
    x, v = ridge_design(train), ridge_design(val)
    gram, rhs = x.T @ x, x.T @ residual(train)
    penalty = np.eye(gram.shape[0])
    penalty[-1, -1] = 0
    candidates = []
    for alpha in (1., 10., 100., 1000., 10000., 100000.):
        weights = np.linalg.solve(gram + alpha * penalty, rhs)
        mse = np.mean((v @ weights - residual(val)) ** 2)
        candidates.append((mse, alpha, weights))
    _, alpha, weights = min(candidates, key=lambda item: item[0])
    np.savez(OUT / 'ridge.npz', alpha=alpha, weights=weights)
    return weights


@torch.inference_mode()
def gru_forecast(part, weights_file, use_residual):
    saved = torch.load(weights_file, weights_only=True)
    model = net()
    model.load_state_dict(saved['weights'])
    model.eval()
    batches = torch.from_numpy(part['z']).split(512)
    forecast = torch.cat([predict(model, batch * saved['mask']) for batch in batches]).numpy()
    return forecast + part['current'] if use_residual else forecast


def blend_weight(target, linear, neural):
    difference = neural - linear
    squared_norm = np.sum(difference ** 2)
    if squared_norm == 0:
        return 0.
    return float(np.clip(np.sum((target - linear) * difference) / squared_norm, 0, 1))


def main():
    OUT.mkdir(exist_ok=True)
    sets, mu, sd = scene_one()
    train, val = sets['train'], sets['val']
    epochs = []
    for inputs in ('I', 'IJ'):
        for seed in SEEDS:
            log = fit_gru(inputs, seed, train['z'], residual(train), val['z'],
                          residual(val), OUT / f'{inputs}_{seed}.pt')
            epochs.extend(log)
            print('trained', inputs, seed, flush=True)
    pd.DataFrame(epochs, columns=['inputs', 'seed', 'epoch', 'val_rmse']).to_csv(
        OUT / 'epochs.csv', index=False)
    ridge = fit_ridge(train, val)
    linear_val = val['current'] + ridge_design(val) @ ridge
    weights = {seed: blend_weight(val['y'], linear_val,
                                  gru_forecast(val, OUT / f'IJ_{seed}.pt', True))
               for seed in SEEDS}
    pd.Series(weights, name='gru_weight').rename_axis('seed').to_csv(OUT / 'blend.csv')
    np.savez(OUT / 'scale.npz', mu=mu, sd=sd)
    records = []
    parts = {'validation': val, 'test': sets['test']}
    parts.update({name: external_record(name, mu, sd) for name in EXTERNAL})
    for split, part in parts.items():
        groups = {'all': np.ones(len(part['t']), dtype=bool)}
        if split == 'test':
            groups.update(stair=part['stair'], after190=part['t'] >= 190)
        outputs = {('hold', 0): part['current'],
                   ('ridge_IJ', 0): part['current'] + ridge_design(part) @ ridge}
        for inputs in ('I', 'IJ'):
            for seed in SEEDS:
                outputs[(f'direct_{inputs}', seed)] = gru_forecast(
                    part, checkpoint(200, inputs, seed), False)
                outputs[(f'residual_{inputs}', seed)] = gru_forecast(
                    part, OUT / f'{inputs}_{seed}.pt', True)
        linear = outputs[('ridge_IJ', 0)]
        for seed, weight in weights.items():
            neural = outputs[('residual_IJ', seed)]
            outputs[('blend_IJ', seed)] = linear + weight * (neural - linear)
        for (method, seed), forecast in outputs.items():
            assert forecast.shape == part['y'].shape and np.isfinite(forecast).all()
            for group, mask in groups.items():
                records.append(dict(split=split, group=group, method=method, seed=seed,
                                    **scores(forecast[mask].astype(float) - part['y'][mask])))
        np.savez_compressed(OUT / f'{split}.npz', t=part['t'], target=part['y'],
                            **{f'{key}_{seed}': value for (key, seed), value in outputs.items()})
    metrics = pd.DataFrame(records)
    metrics.to_csv(OUT / 'metrics.csv', index=False)
    summary = metrics.groupby(['split', 'group', 'method']).rmse.mean().unstack()
    summary.to_csv(OUT / 'summary.csv')
    print(summary.to_string(), flush=True)


if __name__ == '__main__':
    main()
