"""Learn the degree of trust in a causal rolling least-squares mixture."""
import numpy as np
import pandas as pd
import torch

from calibrate_multiscene import OUT as FIXED, validation_replay
from classic_benchmarks import DeltaMLP
from dynamic_blend import coefficient
from experiment import SEEDS
from generalization import RECORDS
from offline_multiscene import OUT as MODELS, Recording, standardize
from protocol import NAME, ROOT
from residual_forecast import FRAMES, STEPS

OUT = ROOT/'dynamic_share_results'
WINDOWS = (25, 100, 400)  # 0.25, 1 and 4 seconds


def recent_share(ticks, frozen, online, target, baseline, window, horizon=STEPS):
    # The forecast at tick k is committed before labels due exactly at k.
    due = ticks + horizon
    left = np.searchsorted(due, ticks-window)
    right = np.searchsorted(due, ticks)
    delta = online-frozen
    cross = np.r_[0., np.cumsum(np.sum(delta*(target-frozen), axis=1))]
    energy = np.r_[0., np.cumsum(np.sum(delta**2, axis=1))]
    energy = energy[right]-energy[left]
    ratio = np.full(len(ticks), baseline)
    np.divide(cross[right]-cross[left], energy, out=ratio, where=energy>1e-12)
    return np.clip(ratio, 0., 1.)


def fit():
    replay = validation_replay()
    fixed = pd.read_csv(FIXED/'weights.csv').set_index('held').online_weight
    splits = pd.read_csv(MODELS/'splits.csv').query("role=='val'").set_index('record')
    folds, candidates = [], []
    for held in RECORDS:
        base = fixed[held]
        folder = MODELS/held
        terms = {w:[] for w in WINDOWS}
        with np.load(folder/'scale.npz') as cfg:
            names = cfg['training'].tolist()
            assert set(names)=={NAME,*RECORDS}-{held}
            mu, sd = cfg['mean'], cfg['scale']
        for record in names:
            row = splits.loc[record]
            ticks = Recording(record).origins(row.first_tick,row.stop_tick,200 if record==NAME else FRAMES)
            x, target, online = replay(record)
            assert len(ticks)==len(target)==row.n
            z = standardize(x,mu,sd)
            for seed in SEEDS:
                model = DeltaMLP(mu,sd).eval()
                model.load_state_dict(torch.load(folder/f'MLP_{seed}.pt',weights_only=True))
                with torch.inference_mode():
                    frozen = model(z).numpy().astype(float)
                delta = online[seed]-frozen
                residual = target-(frozen+base*delta)
                for w in WINDOWS:
                    local = recent_share(ticks,frozen,online[seed],target,base,w)
                    change = (local-base)[:,None]*delta
                    terms[w].append((np.mean(residual**2),np.mean(change*residual),np.mean(change**2)))
        trials = []
        for w in WINDOWS:
            mse, cross, energy = np.mean(terms[w],axis=0)
            strength = coefficient(cross,energy)
            loss = mse-2*strength*cross+strength**2*energy
            assert loss<=mse+1e-12
            trials.append((loss,w,strength))
            candidates.append((held,w,strength,mse,loss))
        _,w,strength=min(trials)
        folds.append((held,base,w,strength))
    pd.DataFrame(candidates,columns=['held','ticks','strength','fixed_val_mse','dynamic_val_mse']).to_csv(OUT/'validation.csv',index=False)
    pd.DataFrame(folds,columns=['held','base','ticks','strength']).to_csv(OUT/'settings.csv',index=False)


def evaluate():
    settings = pd.read_csv(OUT/'settings.csv')
    ref = pd.read_csv(FIXED/'metrics.csv').query("method=='calibrated'").set_index(['held','record','group','seed'])
    rows = []
    for cfg in settings.itertuples():
        for record in (cfg.held, NAME):
            with np.load(MODELS/cfg.held/f'pred_{record}.npz') as data:
                ticks, y = data['ticks'], data['target']
                masks = {k[6:]:data[k] for k in data.files if k.startswith('group_')}
                trace = dict(ticks=ticks)
                for seed in SEEDS:
                    f = data[f'B_{seed}'].astype(float)
                    o = data[f'online_{seed}'].astype(float)
                    recent = recent_share(ticks,f,o,y,cfg.base,cfg.ticks)
                    w = cfg.base + cfg.strength*(recent-cfg.base)
                    # Independent direct fit on the available labels at sampled times.
                    for i in np.unique(np.r_[0,5,6, np.linspace(0,len(ticks)-1,60,dtype=int)]):
                        use = (ticks+STEPS>=ticks[i]-cfg.ticks) & (ticks+STEPS<ticks[i])
                        d=(o-f)[use]
                        expected = coefficient(np.sum(d*(y-f)[use]), np.sum(d*d)) if np.sum(d*d)>1e-12 else cfg.base
                        np.testing.assert_allclose(recent[i],expected,atol=1e-8)
                    cut=len(ticks)//2
                    perturbed=y.copy()
                    perturbed[cut:] += 5.
                    safe=ticks<=ticks[cut]+STEPS
                    np.testing.assert_array_equal(recent[safe],recent_share(ticks,f,o,perturbed,cfg.base,cfg.ticks)[safe])
                    trace[f'w_{seed}']=w
                    for group,mask in masks.items():
                        if not mask.any():
                            continue
                        def rmse(share):
                            return np.sqrt(np.mean(((f+share*(o-f)-y)[mask])**2))
                        fixed=rmse(cfg.base)
                        np.testing.assert_allclose(fixed,ref.loc[cfg.held,record,group,seed].rmse,atol=1e-9)
                        rows.append((cfg.held,record,group,seed,int(mask.sum()),fixed,rmse(recent[:,None]),rmse(w[:,None]),np.mean(w[mask])))
                np.savez_compressed(OUT/f'{cfg.held}__{record}.npz',**trace)
    df=pd.DataFrame(rows,columns=['held','record','group','seed','n','fixed','rolling','dynamic','mean_online_share'])
    df.to_csv(OUT/'metrics.csv',index=False)
    summary=df.groupby(['held','record','group','n'])[['fixed','rolling','dynamic','mean_online_share']].mean().reset_index()
    summary.to_csv(OUT/'summary.csv',index=False)
    aggregate=summary.assign(scope=np.where(summary.record==summary.held,'external','source')).groupby(['scope','group'])[['fixed','rolling','dynamic','mean_online_share']].mean()
    aggregate.to_csv(OUT/'aggregate.csv')
    print(settings.round(5).to_string(index=False),aggregate.round(6).to_string(),sep='\n')


if __name__=='__main__':
    OUT.mkdir(exist_ok=True)
    fit()
    evaluate()
