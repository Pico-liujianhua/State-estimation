"""Five-record holdout for frozen attitude predictors with conditional corrections."""
import argparse
import copy
import multiprocessing
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import torch
from scipy.spatial.transform import Rotation
from torch import nn

from attitude_forecast import DT, OUT as ATTITUDE, angle_errors, orientation, rotation_target
from calibrate_multiscene import segment
from classic_benchmarks import DeltaMLP
from experiment import SEEDS
from generalization import RECORDS
from offline_multiscene import BATCH, EPOCHS, OUT as FOLDS, Recording, balanced_scale, standardize
from protocol import NAME, ROOT
from residual_forecast import FRAMES, STEPS

OUT = ROOT / 'frozen_modality_results'
NAMES = (NAME, *RECORDS)
PARTS = {}
RIDGE = 0.001


def pack(x, mean, sd):
    z = ((x[:, :, :12] - mean[:12]) / sd[:12]).astype('f')
    # [A,G,J] places all three input subsets in contiguous column ranges.
    return torch.from_numpy(np.hstack([z[:, :, lo:hi].reshape(len(x), -1)
                                       for lo, hi in [(3, 6), (0, 3), (6, 12)]]))


class ModalityHeads(nn.Module):
    def __init__(self):
        super().__init__()
        self.heads = nn.ModuleList([
            nn.Sequential(nn.Linear(FRAMES * axes, 10), nn.ReLU(), nn.Linear(10, 10),
                          nn.ReLU(), nn.Linear(10, 3)) for axes in (3, 6, 9)])

    def forward(self, x):
        g = FRAMES * 3
        return torch.stack([head(part) for head, part in
                            zip(self.heads, (x[:, g:2*g], x[:, :2*g], x[:, g:]))], dim=1)


def load_parts():
    for row in pd.read_csv(FOLDS/'splits.csv').itertuples():
        ticks, x, _ = segment(row.record, row)
        assert ticks[-1] + STEPS < row.stop_tick
        y = rotation_target(row.record, ticks).astype('f') - x[:, -1, :3]
        PARTS[row.record, row.role] = (x, y)


def train_heads(excluded, scratch):
    names = [n for n in NAMES if n not in excluded]
    raw = [PARTS[n, 'train'] for n in names]
    mean, sd = balanced_scale(raw)
    def tensors(role):
        return [(pack(x, mean, sd), torch.from_numpy(y)) for x, y in
                (PARTS[n, role] for n in names)]
    train, val = tensors('train'), tensors('val')
    budget = len(PARTS[NAME, 'train'][1])
    selections = []
    for seed in SEEDS:
        torch.manual_seed(seed)
        rng = np.random.default_rng(seed)
        model = ModalityHeads()
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.003)
        best = np.inf
        for epoch in range(1, EPOCHS + 1):
            for offset in range(0, budget, BATCH):
                draws = rng.integers(len(train), size=min(budget-offset, BATCH))
                xs, ys = [], []
                for i, count in zip(*np.unique(draws, return_counts=True)):
                    x, y = train[i]
                    idx = rng.integers(len(y), size=count)
                    xs.append(x[idx])
                    ys.append(y[idx])
                loss = (model(torch.cat(xs)) - torch.cat(ys)[:, None, :]).square().mean()
                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.)
                optimizer.step()
            with torch.inference_mode():
                mse = np.mean([(model(x)-y[:, None, :]).square().mean().item() for x, y in val])
            if mse < best:
                best, chosen = mse, epoch
                weights = copy.deepcopy(model.state_dict())
        model.load_state_dict(weights)
        selections.append((','.join(excluded), seed, chosen, best))
        if len(excluded) == 1:
            folder = OUT/excluded[0]
            folder.mkdir(exist_ok=True)
            torch.save(weights, folder/f'heads_{seed}.pt')
            np.savez(folder/'scale.npz', mean=mean, sd=sd, training=names)
        else:
            # Produce calibration predictions for each outer fold without training
            # or selecting on either its external record or its calibration record.
            for held, cal in [excluded, excluded[::-1]]:
                if held == NAME:
                    continue
                with torch.inference_mode():
                    pred = model(pack(PARTS[cal, 'train'][0], mean, sd)).numpy()
                np.save(scratch/f'{held}_{cal}_{seed}.npy', pred)
    print('Fitted exclusions', ','.join(excluded), flush=True)
    return selections


def motion(x):
    def rms(values):
        return np.sqrt(np.mean(np.square(values), axis=(1, 2)))
    return np.column_stack([rms(np.diff(x[:, :, :3], axis=1)),
                            rms(x[:, :, 3:6] - x[:, :, 3:6].mean(1, keepdims=True)),
                            rms(np.diff(x[:, :, 6:12], axis=1))])


def design(heads, state):
    # Each auxiliary direction is its conditional prediction minus the gyro-only one.
    delta = (heads[:, 1:] - heads[:, :1]).astype(float).transpose(0, 2, 1)
    return (delta[:, :, :, None] * state[:, None, None, :]).reshape(len(heads), 3, -1)


def fit_coefficients(calibration, varying):
    size = 8 if varying else 2
    gram, rhs = np.zeros((size, size)), np.zeros(size)
    for heads, state, y in calibration:
        a = design(heads, state if varying else state[:, :1]).reshape(-1, size)
        residual = (y - heads[:, 0]).ravel()
        gram += a.T @ a / len(a)
        rhs += a.T @ residual / len(a)
    # Same dimensionless ridge strength after scaling each design column to unit RMS.
    return np.linalg.solve(gram + RIDGE * np.diag(gram.diagonal().clip(1e-12)), rhs)


def evaluate(scratch):
    archived = pd.read_csv(ATTITUDE/'metrics.csv').query(
        "held == record and method == 'frozen'").set_index(['held', 'seed', 'group'])
    events = pd.read_csv(ROOT/'sensor_contribution_results/events.csv')
    rows, coeffs = [], []
    for held in RECORDS:
        folder = OUT/held
        with np.load(folder/'scale.npz') as scale:
            names = scale['training'].tolist()
            mean, sd = scale['mean'], scale['sd']
        assert set(names) == set(NAMES) - {held}
        train_motion = {n:motion(PARTS[n, 'train'][0]) for n in names}
        center = np.mean([v.mean(0, dtype=float) for v in train_motion.values()], axis=0)
        spread = np.sqrt(np.mean([((v-center)**2).mean(0) for v in train_motion.values()], axis=0))
        def state(v):
            return np.column_stack((np.ones(len(v)), np.clip((v-center)/spread.clip(1e-9), -3, 3)))
        np.savez(folder/'motion_scale.npz', center=center, spread=spread)
        rec = Recording(held)
        with np.load(ATTITUDE/held/f'forecast_{held}.npz') as saved:
            ticks = saved['ticks']
            start = Rotation.from_quat(saved['start_xyzw'])
            truth = Rotation.from_quat(saved['target_xyzw'])
        np.testing.assert_allclose((truth.inv()*orientation(held)[ticks+STEPS]).magnitude(), 0, atol=1e-12)
        x, _ = rec.part(ticks)
        z, s = pack(x, mean, sd), state(motion(x))
        with np.load(FOLDS/held/'scale.npz') as scale:
            masks = rec.groups(ticks, float(scale['threshold']))
            baseline_z = standardize(x, scale['mean'], scale['scale'])
            baseline = DeltaMLP(scale['mean'], scale['scale'])
        masks.pop('cold_start')
        event_union = np.zeros(len(ticks), bool)
        for e in events.query('held == @held').itertuples():
            t = round(e.start_s * 100)
            m = (ticks >= t) & (ticks < t+100)
            assert m.sum() == e.n and rec.mode[t] == e.entered_mode
            event_union |= m
            masks[f'{e.start_s:.2f}s_{e.entered_mode}'] = m
        if 'switch_1s' in masks:
            np.testing.assert_array_equal(event_union, masks['switch_1s'])
        for seed in SEEDS:
            baseline.load_state_dict(torch.load(ATTITUDE/held/f'MLP_{seed}.pt', weights_only=True))
            model = ModalityHeads()
            model.load_state_dict(torch.load(folder/f'heads_{seed}.pt', weights_only=True))
            with torch.inference_mode():
                rates = {'concat':baseline(baseline_z).numpy().astype(float)}
                heads = model(z).numpy()
            cal = [(np.load(scratch/f'{held}_{n}_{seed}.npy'), state(train_motion[n]),
                    PARTS[n, 'train'][1]) for n in names]
            for label in ('fixed', 'varying'):
                varying = label == 'varying'
                w = fit_coefficients(cal, varying)
                phi = s if varying else s[:, :1]
                rates[label] = x[:, -1, :3] + heads[:, 0] + design(heads, phi) @ w
                for modality, weights in zip(('acc', 'joint'), w.reshape(2, -1)):
                    for feature, weight in zip(('bias', 'gyro_change', 'acc_spread', 'joint_change'), weights):
                        coeffs.append((held, seed, label, modality, feature, weight))
            for label, rate in rates.items():
                pred = start * Rotation.from_rotvec(DT * rate)
                sq = angle_errors(pred, truth)[:, 0]**2
                for group, mask in masks.items():
                    if not mask.any():
                        continue
                    rmse = np.sqrt(sq[mask].mean())
                    if label == 'concat' and group in ('all','stair','low_rotation','switch_1s'):
                        ref = archived.loc[held,seed,group]
                        assert mask.sum() == ref.n
                        np.testing.assert_allclose(rmse, ref.rotation_rmse_deg, atol=1e-7)
                    rows.append((held, seed, group, mask.sum(), label, rmse))
    pd.DataFrame(coeffs, columns=['held','seed','model','modality','feature','coef']).to_csv(
        OUT/'coefficients.csv', index=False)
    df = pd.DataFrame(rows, columns=['held','seed','group','n','model','rotation_rmse_deg'])
    df.to_csv(OUT/'metrics.csv', index=False)
    by_record = df.groupby(['held','group','n','model']).rotation_rmse_deg.mean().unstack()
    by_record.to_csv(OUT/'by_record.csv')
    pooled = by_record.groupby('group').mean()
    pooled['varying_minus_concat'] = pooled.varying-pooled.concat
    pooled['varying_minus_fixed'] = pooled.varying-pooled.fixed
    pooled.to_csv(OUT/'summary.csv')
    print(pooled.round(5).to_string(), flush=True)


def main(workers):
    OUT.mkdir(exist_ok=True)
    load_parts()
    tasks = [(n,) for n in RECORDS] + list(combinations(NAMES, 2))
    with TemporaryDirectory() as temp:
        scratch = Path(temp)
        with ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context('fork')) as pool:
            jobs = [pool.submit(train_heads, task, scratch) for task in tasks]
            selection = [row for job in jobs for row in job.result()]
        pd.DataFrame(selection, columns=['excluded','seed','epoch','balanced_val_mse']).to_csv(
            OUT/'selection.csv', index=False)
        evaluate(scratch)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--workers', type=int, default=4)
    main(parser.parse_args().workers)
