"""Calibrate one fixed online share per leave-one-record-out fold."""
from functools import lru_cache

import numpy as np
import pandas as pd
import torch

from classic_benchmarks import DeltaMLP
from dynamic_blend import coefficient
from experiment import SEEDS
from generalization import RECORDS
from heterogeneous_branches import OUT as BRANCHES, adapt, gru_encoder, normalize
from offline_multiscene import OUT as MODELS, Recording, standardize
from protocol import NAME, ROOT
from residual_forecast import FRAMES, OUT as RESIDUAL, STEPS
from update_gates import OUT as UPDATE, similarity

OUT = ROOT / 'multiscene_blend_results'


def segment(name, row):
    record = Recording(name)
    ticks = record.origins(row.first_tick, row.stop_tick, 200 if name == NAME else FRAMES)
    assert (len(ticks), ticks[0], ticks[-1]) == (row.n, row.first_origin, row.last_origin)
    x, y = record.part(ticks)
    return ticks, x, y


def validation_replay():
    splits = pd.read_csv(MODELS/'splits.csv').set_index(['record', 'role'])
    with np.load(RESIDUAL/'scale.npz') as scale, np.load(UPDATE/'settings.npz') as cfg:
        mu, sd = scale['mu'], scale['sd']
        scales, floor, penalty = cfg['scales'], float(cfg['floor']), float(cfg['penalty'])
    _, train_x, _ = segment(NAME, splits.loc[NAME,'train'])
    train = dict(z=((train_x-mu)/sd).astype('f'), current=train_x[:,-1,:3])
    encoders = {seed: gru_encoder(seed) for seed in SEEDS}
    hidden_scales = {}
    for seed, encode in encoders.items():
        h, _ = encode(train)
        hidden_scales[seed] = np.sqrt((h*h).mean(axis=0)).clip(1e-6)

    @lru_cache(maxsize=None)
    def validation(name):
        ticks, x, y = segment(name, splits.loc[name,'val'])
        part = dict(t=ticks/100, z=((x-mu)/sd).astype('f'), current=x[:,-1,:3], y=y)
        context = similarity(part, scales)
        online = {}
        for seed, encode in encoders.items():
            h, base = encode(part)
            _, online[seed] = adapt(part, normalize(h,hidden_scales[seed]), base, context, floor, penalty)
            cold = ticks <= ticks[0]+STEPS
            np.testing.assert_array_equal(online[seed][cold], base[cold])
        if name == NAME:
            with np.load(BRANCHES/'val.npz') as old:
                np.testing.assert_array_equal(y, old['target'])
                for seed in SEEDS:
                    np.testing.assert_allclose(online[seed], old[f'GRU_adapted_{seed}'], atol=2e-7)
        return x, y, online

    return validation


def calibrate():
    validation = validation_replay()
    selection = pd.read_csv(MODELS/'selection.csv').query("method == 'B'").set_index(['held','seed'])
    with np.load(UPDATE/'settings.npz') as cfg:
        original_weight = float(cfg['blend'])
    weights, statistics = [], []
    for held in RECORDS:
        folder = MODELS/held
        with np.load(folder/'scale.npz') as state:
            names = state['training'].tolist()
            assert set(names) == {NAME, *RECORDS} - {held} and len(names) == 5
            mlp_mu, mlp_sd = state['mean'], state['scale']
        # Each record/seed contributes its mean over time and axes.
        designs, targets = [], []
        fold_stats = []
        for name in names:
            x, y, online = validation(name)
            z = standardize(x, mlp_mu, mlp_sd)
            for seed in SEEDS:
                model = DeltaMLP(mlp_mu, mlp_sd).eval()
                model.load_state_dict(torch.load(folder/f'MLP_{seed}.pt',weights_only=True))
                with torch.inference_mode():
                    frozen = model(z).numpy().astype(float)
                delta = online[seed]-frozen
                residual = y-frozen
                cross = np.mean(delta*residual)
                energy = np.mean(delta**2)
                mse0 = np.mean(residual**2)
                fold_stats.append((held,name,seed,len(y),mse0,cross,energy))
                designs.append(delta.ravel()/np.sqrt(delta.size))
                targets.append(residual.ravel()/np.sqrt(delta.size))
        df = pd.DataFrame(fold_stats, columns=['held','record','seed','n','mlp_mse','cross','energy'])
        for seed, value in df.groupby('seed').mlp_mse.mean().items():
            np.testing.assert_allclose(value, selection.loc[(held,seed),'balanced_val_mse'], rtol=1e-6)
        weight = coefficient(df.cross.mean(), df.energy.mean())
        # Independently reconstruct the constrained least-squares fit.
        fitted = np.linalg.lstsq(np.concatenate(designs)[:,None], np.concatenate(targets), rcond=None)[0][0]
        np.testing.assert_allclose(weight, np.clip(fitted,0,1), atol=1e-10)
        stats = df.mean(numeric_only=True)
        for other in (0., 1., original_weight):
            assert stats.energy*(weight**2-other**2)-2*stats.cross*(weight-other) <= 1e-12
        weights.append((held,weight))
        statistics.append(df)
    pd.concat(statistics).to_csv(OUT/'validation.csv',index=False)
    pd.DataFrame(weights, columns=['held','online_weight']).to_csv(OUT/'weights.csv',index=False)


def evaluate():
    weights = pd.read_csv(OUT/'weights.csv').set_index('held').online_weight
    with np.load(UPDATE/'settings.npz') as cfg:
        locked = float(cfg['blend'])
    previous = pd.read_csv(MODELS/'metrics.csv').set_index(['held','record','group','seed','method'])
    rows = []
    for held, weight in weights.items():
        for name in (held, NAME):
            with np.load(MODELS/held/f'pred_{name}.npz') as saved:
                y = saved['target']
                masks = {key[6:]:saved[key] for key in saved.files if key.startswith('group_')}
                for seed in SEEDS:
                    f = saved[f'B_{seed}'].astype(float)
                    o = saved[f'online_{seed}']
                    for method, w in [('MLP',0.),('GRU',1.),('locked',locked),('calibrated',weight)]:
                        prediction = (1-w)*f+w*o
                        error = prediction-y
                        for group, mask in masks.items():
                            n = int(mask.sum())
                            if not n:
                                continue
                            rmse = np.linalg.norm(error[mask])/np.sqrt(3*n)
                            if method != 'calibrated':
                                old_tag = {'MLP':'B','GRU':'online','locked':'B+GRU'}[method]
                                old = previous.loc[(held,name,group,seed,old_tag)]
                                assert old.n == n
                                np.testing.assert_allclose(rmse,old.rmse,atol=1e-9)
                            else:
                                alt = f[mask] + w*(o[mask]-f[mask])
                                np.testing.assert_allclose(rmse,np.mean((alt-y[mask])**2)**.5,atol=1e-12)
                            rows.append((held,name,group,n,seed,method,rmse))
    df = pd.DataFrame(rows, columns=['held','record','group','n','seed','method','rmse'])
    df.to_csv(OUT/'metrics.csv',index=False)
    summary = df.groupby(['held','record','group','n','method']).rmse.mean().unstack().reset_index()
    summary.to_csv(OUT/'summary.csv',index=False)
    methods = ['MLP','GRU','locked','calibrated']
    aggregate = summary.assign(scope=np.where(summary.held==summary.record,'external','source')).groupby(['scope','group'])[methods].mean()
    aggregate.to_csv(OUT/'aggregate.csv')
    print(weights.to_string(),aggregate.round(6).to_string(),sep='\n')
    print(f'Checked {len(rows)} RMSEs.')


if __name__ == '__main__':
    OUT.mkdir(exist_ok=True)
    calibrate()
    evaluate()
