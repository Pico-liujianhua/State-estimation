"""Forecast a short-horizon relative body rotation with the rolling dual-branch baseline."""
import argparse
from functools import lru_cache

import numpy as np
import pandas as pd
import torch
from scipy.spatial.transform import Rotation

from calibrate_multiscene import segment
from experiment import SEEDS, fit_gru
from generalization import RECORDS
from heterogeneous_branches import adapt, gru_encoder, normalize
from learn_dynamic_share import OUT as ROLLING, recent_share
from offline_multiscene import OUT as MODELS, Recording, fit_mlp, standardize
from protocol import NAME, ROOT
from residual_forecast import OUT as RESIDUAL, STEPS
from update_gates import OUT as UPDATE, similarity

OUT = ROOT / 'attitude_results'
DT = STEPS / 100
SCORES = ['rotation_rmse_deg', 'roll_rmse_deg', 'pitch_rmse_deg', 'yaw_rmse_deg']


@lru_cache(None)
def orientation(name):
    with np.load(OUT / f'orientation_{name}.npz') as q:
        return Rotation.from_quat(q['xyzw'])


def rotation_target(name, ticks, horizon=STEPS):
    q = orientation(name)
    return (q[ticks].inv() * q[ticks + horizon]).as_rotvec() / (horizon / 100)


def valid_targets(ticks, horizon, stop, record):
    valid = ticks + horizon < stop
    inside = np.flatnonzero(valid)
    valid[inside] = record.ok[ticks[inside]+horizon]
    return valid


def angle_errors(pred, truth):
    angle = np.rad2deg((pred.inv() * truth).magnitude())
    # Independent sign-invariant quaternion check, including near-zero errors.
    dot = np.abs(np.sum(pred.as_quat() * truth.as_quat(), axis=1)).clip(0, 1)
    np.testing.assert_allclose(angle, np.rad2deg(2*np.arccos(dot)), atol=5e-6)
    euler = pred.as_euler('xyz', degrees=True) - truth.as_euler('xyz', degrees=True)
    return np.column_stack((angle, (euler + 180) % 360 - 180))


def main(horizon=STEPS):
    dt = horizon / 100
    out = OUT if horizon == STEPS else ROOT / f'attitude_{10*horizon}ms_results'
    out.mkdir(exist_ok=True)
    manifest = []
    splits = pd.read_csv(MODELS/'splits.csv').set_index(['record', 'role'])
    parts = {}
    for (name, role), row in splits.iterrows():
        ticks, x, _ = segment(name, row)
        rec = Recording(name)
        valid = valid_targets(ticks, horizon, row.stop_tick, rec)
        ticks, x = ticks[valid], x[valid]
        assert ticks[-1]+horizon < row.stop_tick
        parts[name, role] = x, rotation_target(name, ticks, horizon).astype('f')
        manifest.append((name, role, len(ticks), ticks[0], ticks[-1], ticks[-1]+horizon))
    pd.DataFrame(manifest,columns=['record','role','n','first','last','last_target']).to_csv(out/'splits.csv',index=False)

    cfg = np.load(UPDATE/'settings.npz')
    src_scale = np.load(RESIDUAL/'scale.npz')
    def prep(x):
        return standardize(x, src_scale['mu'], src_scale['sd']).numpy()

    tx, ty = parts[NAME, 'train']
    vx, vy = parts[NAME, 'val']
    train_z, val_z = prep(tx), prep(vx)
    encoders, hidden_scale = {}, {}
    logs = []
    for seed in SEEDS:
        logs.extend(fit_gru('IJ', seed, train_z, ty-tx[:, -1, :3], val_z,
                            vy-vx[:, -1, :3], out/f'IJ_{seed}.pt'))
        encoders[seed] = gru_encoder(seed, out)
        hidden, _ = encoders[seed](dict(z=train_z, current=tx[:, -1, :3]))
        hidden_scale[seed] = np.sqrt((hidden**2).mean(0)).clip(1e-6)
        print('Trained source GRU', seed, flush=True)
    pd.DataFrame(logs, columns=['input','seed','epoch','val_rmse_rate']).to_csv(out/'gru_training.csv', index=False)

    rows, selection = [], []
    for fold in pd.read_csv(ROLLING/'settings.csv').itertuples():
        folder = out/fold.held
        folder.mkdir(exist_ok=True)
        with np.load(MODELS/fold.held/'scale.npz') as scale:
            names = scale['training'].tolist()
            assert names[0] == NAME and set(names) == {NAME, *RECORDS} - {fold.held}
            mean, sd, threshold = scale['mean'], scale['scale'], float(scale['threshold'])
        def mlp_data(role):
            return [(standardize(x, mean, sd), torch.from_numpy(y))
                    for x, y in (parts[n, role] for n in names)]
        train, val = mlp_data('train'), mlp_data('val')
        models = {}
        for seed in SEEDS:
            model, epoch, mse = fit_mlp(train, val, mean, sd, seed, folder/f'MLP_{seed}.pt')
            models[seed] = model
            selection.append((fold.held, seed, epoch, mse))
        for name in (fold.held, NAME):
            with np.load(MODELS/fold.held/f'pred_{name}.npz') as old:
                rec = Recording(name)
                ticks = old['ticks']
                stop = 25000 if name == NAME else len(rec.grid)
                valid = valid_targets(ticks, horizon, stop, rec)
                ticks = ticks[valid]
                x, gyro_label = rec.part(ticks)
                np.testing.assert_array_equal(gyro_label, old['target'][valid])
                current = x[:, -1, :3]
                q = orientation(name)
                start, truth = q[ticks], q[ticks + horizon]
                y = rotation_target(name, ticks, horizon)
                def advance(rate):
                    return start * Rotation.from_rotvec(dt * rate)
                assert (advance(y).inv()*truth).magnitude().max() < 1e-12
                data = dict(z=prep(x), current=current, y=y, t=ticks/100)
                context = similarity(data, cfg['scales'], horizon)
                z = standardize(x, mean, sd)
                groups = rec.groups(ticks, threshold, horizon)
                if horizon != STEPS:
                    with np.load(OUT/fold.held/f'forecast_{name}.npz') as previous:
                        np.testing.assert_array_equal(previous['ticks'][valid],ticks)
                        ref50 = {s:Rotation.from_quat(previous[f'rolling_xyzw_{s}'][valid]) for s in SEEDS}
                        truth50 = Rotation.from_quat(previous['target_xyzw'][valid])
                    assert (truth50.inv()*q[ticks+STEPS]).magnitude().max() < 1e-12
                saved = dict(ticks=ticks, start_xyzw=start.as_quat(), target_xyzw=truth.as_quat())
                for seed in SEEDS:
                    hidden, prior = encoders[seed](data)
                    _, online = adapt(data, normalize(hidden, hidden_scale[seed]), prior, context,
                                      float(cfg['floor']), float(cfg['penalty']), horizon)
                    with torch.inference_mode():
                        frozen = models[seed](z).numpy().astype(float)
                    w = recent_share(ticks, frozen, online, y, fold.base, fold.ticks, horizon)
                    cut = len(y)//2
                    disturbed = y.copy()
                    disturbed[cut:] += 3
                    safe = ticks <= ticks[cut] + horizon
                    np.testing.assert_array_equal(w[safe], recent_share(ticks, frozen, online, disturbed, fold.base, fold.ticks, horizon)[safe])
                    roll = frozen + w[:, None]*(online-frozen)
                    forecasts = dict(hold=start, constant_gyro=advance(current),
                                     frozen=advance(frozen), online=advance(online),
                                     fixed=advance(frozen+fold.base*(online-frozen)), rolling=advance(roll))
                    if horizon == STEPS:
                        f, o = old[f'B_{seed}'].astype(float), old[f'online_{seed}'].astype(float)
                        prior_w = recent_share(ticks, f, o, gyro_label, fold.base, fold.ticks)
                        endpoint_gyro = f + prior_w[:, None]*(o-f)
                        forecasts['gyro_transfer'] = advance((current+endpoint_gyro)/2)
                    else:
                        forecasts['rolling_50ms_matched'] = ref50[seed]
                    saved[f'rolling_xyzw_{seed}'] = forecasts['rolling'].as_quat()
                    saved[f'online_share_{seed}'] = w
                    for method, pred in forecasts.items():
                        e = angle_errors(pred, truth50 if method == 'rolling_50ms_matched' else truth)
                        for group, mask in groups.items():
                            if method == 'rolling_50ms_matched' and group == 'cold_start':
                                # Cold-start duration changes with feedback delay.
                                continue
                            if mask.any():
                                rows.append((fold.held, name, seed, group, method, mask.sum(),
                                             *np.sqrt((e[mask]**2).mean(0))))
                np.savez_compressed(folder/f'forecast_{name}.npz', **saved)
        print('Completed fold', fold.held, flush=True)
    pd.DataFrame(selection, columns=['held','seed','epoch','val_mse_rate']).to_csv(out/'mlp_selection.csv', index=False)
    df = pd.DataFrame(rows, columns=['held','record','seed','group','method','n',*SCORES])
    df.to_csv(out/'metrics.csv', index=False)
    summary = df.groupby(['held','record','group','method','n'])[SCORES].mean().reset_index()
    summary.to_csv(out/'summary.csv', index=False)
    summary['scope'] = np.where(summary.held == summary.record, 'external', 'source')
    agg = summary.groupby(['scope','group','method'])[SCORES].mean()
    agg.to_csv(out/'aggregate.csv')
    print(agg.loc['external','all'].round(5), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--horizon-ms', type=int, choices=(50,100), default=50)
    main(parser.parse_args().horizon_ms//10)
