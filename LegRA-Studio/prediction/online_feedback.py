"""Delayed, single-pass online adaptation of a pretrained gyro predictor on staircase 1."""
import numpy as np
import pandas as pd
import torch

from classic_benchmarks import DeltaMLP, OUT as BASE
from experiment import SEEDS
from protocol import ROOT
from residual_forecast import scene_one

OUT = ROOT / 'online_results'
HORIZON = 5  # 100 Hz ticks
PENALTIES = (10., 100., 1000., 10000., np.inf)
DOSES = (0, 1, 2, 4)


@torch.inference_mode()
def fixed_features(sets, mu, sd, seed, extra_splits=()):
    state = torch.load(BASE / f'DeltaMLP_IJ_{seed}.pt', weights_only=True)
    model = DeltaMLP(mu, sd).eval()
    model.load_state_dict(state['weights'])
    hidden = model.delta[:-1]
    def encode(part):
        x = torch.from_numpy(part['z']) * state['mask']
        return hidden(x).numpy().astype(float), model(x).numpy().astype(float)
    train_hidden, _ = encode(sets['train'])
    scale = np.sqrt(np.mean(train_hidden**2, axis=0)).clip(1e-6)
    encoded = {}
    for split in ('val', 'test', *extra_splits):
        h, base = encode(sets[split])
        encoded[split] = (np.column_stack((h / scale, np.ones(len(h)))), base)
        if split in ('val', 'test'):
            with np.load(BASE / f'{split}.npz') as ref:
                np.testing.assert_array_equal(ref['t'], sets[split]['t'])
                np.testing.assert_array_equal(ref['target'], sets[split]['y'])
                np.testing.assert_allclose(base, ref[f'DeltaMLP_IJ_{seed}'], atol=2e-6)
    return encoded


def replay(ticks, h, base, y, penalty):
    pred = base.copy()
    used = np.zeros(len(ticks), dtype=int)
    if np.isinf(penalty):
        return pred, used
    inv = np.eye(h.shape[1]) / penalty
    weights = np.zeros((h.shape[1], 3))
    next_label = 0
    for i, tick in enumerate(ticks):
        # Commit the forecast before learning from labels arriving at this tick.
        pred[i] += h[i] @ weights
        used[i] = next_label
        while next_label <= i and ticks[next_label] + HORIZON <= tick:
            x = h[next_label]
            v = inv @ x
            gain = v / (1 + x @ v)
            error = y[next_label] - base[next_label] - x @ weights
            weights += np.outer(gain, error)
            inv -= np.outer(gain, v)
            next_label += 1
    return pred, used


def prefix_weights(h, residuals, penalty):
    """Batch ridge equals the online correction after the same matured feedback."""
    if len(h) == 0 or np.isinf(penalty):
        return np.zeros((h.shape[1], 3))
    return np.linalg.solve(h.T @ h + penalty * np.eye(h.shape[1]), h.T @ residuals)


def rmse(prediction, target):
    return np.sqrt(np.mean((prediction - target) ** 2))


def main():
    OUT.mkdir(exist_ok=True)
    sets, mu, sd = scene_one()
    features = {s: fixed_features(sets, mu, sd, s) for s in SEEDS}
    val, test = sets['val'], sets['test']
    vt, tt = (np.rint(p['t'] * 100).astype(int) for p in (val, test))
    selection = []
    for penalty in PENALTIES:
        for seed in SEEDS:
            p, _ = replay(vt, *features[seed]['val'], val['y'], penalty)
            selection.append((penalty, seed, rmse(p, val['y'])))
    grid = pd.DataFrame(selection, columns=['penalty', 'seed', 'rmse'])
    grid.to_csv(OUT / 'validation.csv', index=False)
    penalty = grid.groupby('penalty').rmse.mean().idxmin()
    groups = {'all': tt >= tt[0], 'stair': test['stair'], 'after190': tt >= 19000}
    records = dict(t=test['t'], target=test['y'], stair=test['stair'], penalty=penalty)
    rows, doses = [], []
    for seed in SEEDS:
        h, base = features[seed]['test']
        y = test['y']
        online, used = replay(tt, h, base, y, penalty)
        records[f'frozen_{seed}'], records[f'online_{seed}'] = base, online
        records['feedback_count'] = used
        for group, mask in groups.items():
            rows.append((seed, group, mask.sum(), rmse(base[mask], y[mask]), rmse(online[mask], y[mask])))
            if group == 'all':
                continue
            start = tt[mask][0]
            evaluate = mask & (tt >= start + 100 * max(DOSES))
            for seconds in DOSES:
                # All snapshots start from the pretrained head, adapt inside this
                # segment only, and stay frozen during the identical evaluation tail.
                available = mask & (tt + HORIZON < start + 100 * seconds)
                w = prefix_weights(h[available], y[available] - base[available], penalty)
                estimate = base[evaluate] + h[evaluate] @ w
                doses.append((seed, group, seconds, available.sum(), evaluate.sum(), rmse(estimate, y[evaluate])))
        # Independent closed-form check and chronological audit of every update count.
        if np.isfinite(penalty):
            counts = np.r_[0, np.searchsorted(tt + HORIZON, tt[:-1], side='right')]
            np.testing.assert_array_equal(used, counts)
        for i in (0, 5, 6, 80, 1250, len(tt)-1):
            n = used[i]
            w = prefix_weights(h[:n], y[:n] - base[:n], penalty)
            np.testing.assert_allclose(online[i], base[i] + h[i] @ w, atol=2e-8)
    metrics = pd.DataFrame(rows, columns=['seed', 'group', 'n', 'frozen', 'online'])
    metrics.to_csv(OUT / 'metrics.csv', index=False)
    dose = pd.DataFrame(doses, columns=['seed', 'group', 'seconds', 'n_feedback', 'n_test', 'rmse'])
    dose.to_csv(OUT / 'exposure.csv', index=False)
    np.savez_compressed(OUT / 'predictions.npz', **records)
    print('Selected penalty:', penalty, '\n', grid.groupby('penalty').rmse.mean())
    print(metrics.groupby('group')[['frozen','online']].mean())
    print(dose.groupby(['group','seconds']).rmse.mean())


if __name__ == '__main__':
    main()
