"""Matched TRON1 attitude evaluation using the authors' Qian encoder and DSOF backbones."""
import argparse
import copy
import hashlib
import importlib.util
import itertools
import multiprocessing as mp
import sys
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache, partial
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch
from scipy.spatial.transform import Rotation
from torch import nn

from attitude_forecast import DT, OUT as BASE, orientation, rotation_target
from attitude_onenet import OneNet, replay as replay_onenet
from classic_benchmarks import LSTM
from tcn_forecast import TemporalConvNet
from calibrate_multiscene import segment
from experiment import SEEDS
from generalization import RECORDS
from offline_multiscene import OUT as FOLDS, Recording
from protocol import NAME, ROOT

OUT = ROOT / 'attitude_paper_comparison_results'
LEG = ROOT / 'attitude_leg_modulation_results'
METHODS = ('qian_full', 'dsof', 'lstm', 'tcn', 'onenet_fsnet')
H = 5
BUDGET = 9795
BATCH = 256
EPOCHS = 20
QIAN_SHA = '9db5de74e9a42e131762448c0331a3d9b7fdb6d38431a0e1ec350430e0d5d44b'
DSOF_SHAS = {'DLinear.py': '7a9fd83e1869f3a7442b70ececab9d94512e8045c7eebd1568255ed96123060a',
             'MLP.py': 'e47c57117371c55fe797a6896a6ce88f7ba7181a46deb8d689ade4a902819827',
             'blocks/trendDecomposition.py': '0e35d9ed7ffb85457bc8bd23d32754b1f18bad965f223f6f5691d094b5801ad1'}


def upstream(path, name, digest):
    if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError(f'Upstream file changed: {path}')
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class Qian(nn.Module):
    def __init__(self, source):
        super().__init__()
        module = upstream(source/'qian/model.py', 'qian_author', QIAN_SHA)
        self.net = module.QuadrupedTrajectoryTransformer(
            d_imu=6, d_joint=6, d_force=1, d_terrain=1, fsample=100.,
            pred_steps=1, d_out=3)
        self.register_buffer('grid', torch.arange(20, dtype=torch.float32)[None])
        self.register_buffer('adjacent', torch.tensor([[0.] + [1.] * 19]))

    def forward(self, x, gyro):
        # Identical grid for every item. Broadcast the author's RTE instead of
        # running an identical time embedding separately for every batch row.
        n = self.net
        zero = torch.zeros_like(x[:, :, :1])
        hidden = n.input_proj(x[:, :, :6], x[:, :, 6:], zero, zero)
        time = n.rte.encode(self.adjacent)
        encoded, _ = n.encoder(hidden + n.adj_dt_proj(time), timestamps=self.grid, r_dt=time)
        tail = encoded[:, -n.pool_K:]
        weights = (tail @ n.pool_iota).softmax(dim=1)
        return gyro + n.head((weights.unsqueeze(-1)*tail).sum(1))


class DSOF(nn.Module):
    def __init__(self, source):
        super().__init__()
        src = source/'iclr2025_dsof-main/src'
        sys.path.insert(0, str(src))
        folder = src/'models'
        if hashlib.sha256((folder/'blocks/trendDecomposition.py').read_bytes()).hexdigest() != DSOF_SHAS['blocks/trendDecomposition.py']:
            raise ValueError('Unexpected DLinear decomposition source')
        teacher = upstream(folder/'DLinear.py', 'author_dlinear', DSOF_SHAS['DLinear.py'])
        student = upstream(folder/'MLP.py', 'author_student', DSOF_SHAS['MLP.py'])
        cfg = SimpleNamespace(pred_len=H, individual=False, enc_in=3, mlp_width=16,
                              mlp_dropout=0., mlp_depth=3, act_str='Identity')
        self.teacher = nn.ModuleDict(dict(sensor=nn.Linear(12, 3), time=teacher.Model(cfg, 20)))
        self.student = nn.ModuleDict(dict(sensor=nn.Linear(12, 3), time=student.Model(cfg, 20+H)))

    def forward(self, x, gyro):
        pred_t = self.teacher['time'](self.teacher['sensor'](x))['pred'] + gyro[:, None]
        # Causal history plus detached teacher future, as in the residual DSOF release.
        z = torch.cat((self.student['sensor'](x), pred_t.detach()), dim=1)
        total = pred_t.detach() + self.student['time'](z)['pred']
        return pred_t, total


def compose(rate):
    if rate.ndim == 2:
        return Rotation.from_rotvec(DT * rate)
    result = Rotation.identity(len(rate))
    for j in range(H):
        result = result * Rotation.from_rotvec(.01 * rate[:, j])
    return result


def make_part(name, ticks, x, mean, std):
    q = orientation(name)
    one = (q[:-1].inv() * q[1:]).as_rotvec() * 100
    steps = one[ticks[:, None] + np.arange(H)]
    total = rotation_target(name, ticks)
    truth = q[ticks].inv() * q[ticks+H]
    assert (compose(steps).inv()*truth).magnitude().max() < 1e-10
    z = ((x[:, :, :12] - mean[:12]) / std[:12]).astype('f')
    return (torch.from_numpy(z), torch.tensor(x[:, -1, :3], dtype=torch.float32),
            torch.tensor(total, dtype=torch.float32), torch.tensor(steps, dtype=torch.float32),
            truth, ticks)


@lru_cache(maxsize=1)
def data(held):
    bounds = pd.read_csv(FOLDS/'splits.csv').set_index(['record', 'role'])
    with np.load(FOLDS/held/'scale.npz') as scale:
        names = scale['training'].tolist()
        mean, std = scale['mean'], scale['scale']
    assert names[0] == NAME and set(names) == {NAME, *RECORDS} - {held}
    parts = {}
    for name, role in itertools.product(names, ('train', 'val')):
        row = bounds.loc[name, role]
        ticks, x, _ = segment(name, row)
        assert ticks[0]-19 >= row.first_tick and ticks[-1]+H < row.stop_tick
        parts[name, role] = make_part(name, ticks, x, mean, std)
    with np.load(BASE/held/f'forecast_{held}.npz') as ref:
        test_ticks = ref['ticks']
        test = make_part(held, test_ticks, Recording(held).part(test_ticks)[0], mean, std)
        assert (test[4].inv()* (Rotation.from_quat(ref['start_xyzw']).inv()*Rotation.from_quat(ref['target_xyzw']))).magnitude().max() < 1e-10
    return names, parts, test


def batches(arrays, batch_size=512):
    for first in range(0, len(arrays[0]), batch_size):
        yield arrays[0][first:first+batch_size], arrays[1][first:first+batch_size]


@torch.no_grad()
def offline_forecast(model, method, part):
    output = []
    for x, g in batches(part):
        device = next(model.parameters()).device
        with torch.autocast('cuda', dtype=torch.bfloat16, enabled=device.type == 'cuda'):
            val = model(x.to(device)) if method in ('lstm', 'tcn') else model(x.to(device), g.to(device))
        output.append((val[1] if method == 'dsof' else val).float().cpu().numpy())
    return np.concatenate(output)


def fit(method, held, seed, source, device, *, training=None, direct_factory=None):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    # Nested calibration may pass a smaller split that excludes two recordings.
    names, parts = data(held)[:2] if training is None else training
    if direct_factory is not None:
        if method not in ('lstm', 'tcn'):
            raise ValueError("Only direct rate predictors support a custom model")
        model = direct_factory()
    elif method in ('lstm', 'tcn'):
        model = (LSTM if method == 'lstm' else TemporalConvNet)(input_size=12)
    elif method == 'onenet_fsnet':
        np.random.seed(seed)  # The author's time-branch training mask uses NumPy.
        model = OneNet(source)
    else:
        model = DSOF(source) if method == 'dsof' else Qian(source)
    model = model.to(device)
    if method == 'qian_full':
        model.eval()
        with torch.no_grad():
            x, g = parts[NAME, 'val'][0][:3], parts[NAME, 'val'][1][:3]
            x, g = x.to(device), g.to(device)
            zeros = torch.zeros_like(x[:, :, :1])
            original, _ = model.net(x[:, :, :6], x[:, :, 6:], zeros, zeros, model.grid.expand(3, -1))
            torch.testing.assert_close(model(x, g), g+original[:, 0], atol=2e-6, rtol=1e-5)
    lr = 1e-4 if method == 'qian_full' else .003
    if method == 'onenet_fsnet':
        optimizer, opt_weight, opt_decision = model.optimizers(.001)
    else:
        optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
    scheduler = None
    if method == 'qian_full':
        batches_per_epoch = int(np.ceil(BUDGET / BATCH))
        def lr_factor(step):
            if step < batches_per_epoch:
                return (step + 1) / batches_per_epoch
            elapsed = (step - batches_per_epoch) / ((EPOCHS-1)*batches_per_epoch)
            return .5 * (1. + np.cos(np.pi * elapsed))
        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_factor)
    best, state, history = np.inf, None, []
    for epoch in range(1, EPOCHS+1):
        model.train()
        for start in range(0, BUDGET, BATCH):
            count = min(BATCH, BUDGET-start)
            selected, counts = np.unique(rng.integers(len(names), size=count), return_counts=True)
            chunks = []
            for record, n in zip(selected, counts):
                p = parts[names[record], 'train']
                idx = rng.integers(len(p[0]), size=n)
                chunks.append((p[0][idx], p[1][idx], p[3 if method=='dsof' else 2][idx]))
            x, g, y = (torch.cat(items).to(device) for items in zip(*chunks))
            with torch.autocast('cuda', dtype=torch.bfloat16, enabled=device == 'cuda'):
                if method in ('lstm', 'tcn'):
                    pred = model(x)
                elif method == 'onenet_fsnet':
                    pred = model.branches(x)
                else:
                    pred = model(x, g)
            if method in ('onenet_fsnet','dsof'):
                loss = (pred[0]-y).square().mean() + (pred[1]-y).square().mean()
            else:
                loss = (pred-y).square().mean()
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.)
            optimizer.step()
            if method == 'onenet_fsnet':
                model.remember_gradients()
                model.update_gate(*pred, y, opt_weight, opt_decision, online=False)
            if scheduler is not None:
                scheduler.step()
        model.eval()
        # Validation must not change the FSNet controller memory in the checkpoint.
        val_model = copy.deepcopy(model) if method == 'onenet_fsnet' else model
        val = []
        for name in names:
            part = parts[name, 'val']
            error = (compose(offline_forecast(val_model, method, part)).inv()*part[4]).magnitude()
            val.append(np.rad2deg(np.sqrt(np.mean(error**2))))
        score = np.mean(val)
        history.append((epoch, score))
        if method == 'qian_full' and epoch % 5 == 0:
            print(held, seed, 'epoch', epoch, 'validation', round(score, 5), flush=True)
        if score < best:
            best, state, best_epoch = score, copy.deepcopy(model.state_dict()), epoch
    assert state is not None
    model.load_state_dict(state)
    return model, best_epoch, history


def online_forecast(model, p, seed, verify=False):
    # Commit first; updates using labels whose endpoint equals the current tick
    # can affect only subsequent issued forecasts. Neither mode nor future IMU is used.
    x, gyro, _, labels, _, ticks = p
    assert np.all(np.diff(ticks) == 1)
    rng = np.random.default_rng(seed)
    replay = torch.optim.AdamW(model.parameters(), lr=1e-4)
    fast = torch.optim.AdamW(model.student.parameters(), lr=1e-4)
    weights = torch.tensor([.9**j for j in range(H)])[None, :, None]
    out = np.empty((len(x), H, 3), np.float32)
    for i in range(len(x)):
        with torch.no_grad():
            out[i] = model(x[i:i+1], gyro[i:i+1])[1][0].numpy()
        last = i-H
        if last >= 31:
            ix = rng.choice(np.arange(max(0, last-299), last+1), size=32, replace=False)
            if verify:
                assert np.all(ticks[ix]+H <= ticks[i])
            teacher, student = model(x[ix], gyro[ix])
            loss = (teacher-labels[ix]).square().mean() + (student-labels[ix]).square().mean()
            replay.zero_grad()
            loss.backward()
            replay.step()
        if i:
            # Same one-step interval in both overlapping forecasts. Increment j
            # is in the local frame at its own start, independent of the issue frame.
            with torch.no_grad():
                next_t = model.teacher['time'](model.teacher['sensor'](x[i:i+1]))['pred'] + gyro[i:i+1,None]
                targets = torch.cat((labels[i-1:i, :1], next_t[:, :-1]), dim=1)
            previous = model(x[i-1:i], gyro[i-1:i])[1]
            fast.zero_grad()
            ((previous-targets).square()*weights).mean().backward()
            fast.step()
    return out


def filename(method, held, seed, suffix):
    return OUT/f'{method}_{held}_{seed}.{suffix}'


def run_job(job, source, device='cpu'):
    method, held, seed = job
    torch.set_num_threads(1)
    model, epoch, history = fit(method, held, seed, source, device)
    params = sum(p.numel() for p in model.parameters())
    torch.save({k:v.detach().cpu() for k,v in model.state_dict().items()}, filename(method, held, seed, 'pt'))
    _, _, part = data(held)
    if method == 'dsof':
        # Perturb all labels ending at or after tick 40. Outputs through tick 40
        # must remain identical, and the next tick may react. Include ER and TD.
        n = 64
        small = tuple(i[:n] for i in part)
        changed = list(small)
        changed[3] = small[3].clone()
        ends = np.arange(n)[:, None] + np.arange(1,H+1)
        changed[3][ends >= 40] += 1.
        prefix = online_forecast(copy.deepcopy(model), small, seed, True)
        alternate = online_forecast(copy.deepcopy(model), changed, seed, True)
        np.testing.assert_array_equal(prefix[:41], alternate[:41])
        assert not np.array_equal(prefix[41:], alternate[41:])
        pred = online_forecast(model, part, seed)
        np.testing.assert_array_equal(prefix, pred[:n])
    elif method == 'onenet_fsnet':
        x, _, y, _, _, ticks = part
        n, first_change = 48, 25
        prefix = replay_onenet(copy.deepcopy(model), x[:n], y[:n], ticks[:n], H, seed)
        changed = y[:n].clone()
        changed[first_change:] += 1.
        alternate = replay_onenet(copy.deepcopy(model), x[:n], changed, ticks[:n], H, seed)
        until = first_change+H+1
        np.testing.assert_array_equal(prefix[:until], alternate[:until])
        assert not np.array_equal(prefix[until:], alternate[until:])
        pred = replay_onenet(model, x, y, ticks, H, seed)
        np.testing.assert_array_equal(prefix, pred[:n])
    else:
        pred = offline_forecast(model, method, part)
    rot = compose(pred)
    assert np.isfinite(rot.as_quat()).all()
    temp = filename(method, held, seed, 'partial.npz')
    np.savez_compressed(temp, ticks=part[5], rel_xyzw=rot.as_quat(),
                        val=np.array(history), epoch=epoch, parameters=params)
    temp.replace(filename(method, held, seed, 'npz'))
    print(f'Completed {method} {held} {seed}; epoch {epoch}; parameters {params}', flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--source', type=Path, default=Path('/tmp/tron1-pk-source'))
    parser.add_argument('--device', choices=['cuda','cpu'], default='cpu')
    parser.add_argument('--workers', type=int, default=6)
    parser.add_argument('--method', choices=METHODS, nargs='+', default=METHODS)
    args = parser.parse_args()
    OUT.mkdir(exist_ok=True)
    jobs = [j for j in itertools.product(args.method, RECORDS, SEEDS) if not filename(*j, 'npz').exists()]
    if args.device == 'cuda':
        if args.method != ['qian_full']:
            parser.error('CUDA run is dedicated to the full Qian encoder')
        for job in jobs:
            run_job(job, args.source, 'cuda')
    else:
        with ProcessPoolExecutor(max_workers=args.workers, mp_context=mp.get_context('fork')) as pool:
            list(pool.map(partial(run_job, source=args.source), jobs))


if __name__ == '__main__':
    main()
