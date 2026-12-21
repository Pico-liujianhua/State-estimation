"""Leave one external recording out; change the frozen predictor only."""
import numpy as np
import pandas as pd
import torch

from classic_benchmarks import DeltaMLP
from experiment import SEEDS
from generalization import RECORDS
from heterogeneous_branches import OUT as ARCHIVE
from protocol import NAME, ROOT
from residual_forecast import FRAMES, STEPS
from update_gates import OUT as UPDATE

OUT = ROOT / 'offline_multiscene_results'
EPOCHS = 20
BATCH = 256


class Recording:
    def __init__(self, name):
        with np.load(ROOT / 'cache' / f'{name}.npz') as data:
            self.x, self.mode, self.ok = data['x'], data['mode'], data['ok']
            self.grid = data['grid']
            self.oldest = np.minimum(data['imu_ns'], data['joint_ns'])
        self.history = np.arange(1-FRAMES, 1)
        self.name = name

    def origins(self, first, stop, common_frames=FRAMES, whole_record=False):
        ticks = np.arange(first + common_frames - 1, stop - STEPS)
        good = self.ok if whole_record else self.ok & (self.oldest >= self.grid[first])
        lost = np.r_[0, np.cumsum(~good)]
        valid = (lost[ticks+1] == lost[ticks+1-common_frames]) & good[ticks+STEPS]
        return ticks[valid]

    def part(self, ticks):
        return (self.x[ticks[:, None]+self.history], self.x[ticks+STEPS, :3])

    def groups(self, ticks, threshold, horizon=STEPS):
        window, _ = self.part(ticks)
        motion = np.sqrt(np.mean(np.sum(window[:, :, :3]**2, axis=2), axis=1))
        groups = {'all': np.ones(len(ticks), bool), 'low_rotation': motion <= threshold,
                  'cold_start': ticks <= ticks[0]+horizon}
        # Cached switch marks the ten ticks preceding each actual mode entry.
        starts = np.flatnonzero((self.mode[:-1]=='switch') & (self.mode[1:]!='switch'))+1
        if len(starts):
            mode = self.mode.copy()
            transitions = []
            for start in starts:
                j = start - 1
                while j >= 0 and mode[j] == 'switch':
                    j -= 1
                previous = mode[j] if j >= 0 else 'unknown'
                mode[j+1:start] = previous
                if {previous, mode[start]} == {'stair','walk'}:
                    transitions.append(start)
            groups['stair'] = (mode[ticks[:,None]+np.arange(horizon+1)]=='stair').all(1)
            groups['switch_1s'] = np.isin(ticks, [s+i for s in transitions for i in range(100)])
        if self.name == NAME:
            groups['after190'] = ticks >= 19000
        return groups


def standardize(x, mean, scale):
    z = ((x - mean) / scale).astype('f')
    z[:, :, 12:] = 0
    return torch.from_numpy(z)


def balanced_scale(parts):
    means = np.array([x.mean(axis=(0,1), dtype=float) for x, _ in parts])
    variances = np.array([x.var(axis=(0,1), dtype=float) for x, _ in parts])
    mean = means.mean(0)
    return mean, np.sqrt((variances + (means-mean)**2).mean(0)).clip(1e-6)


def fit_mlp(train, val, mean, scale, seed, dest, *, model_class=DeltaMLP, training_loss=None):
    torch.manual_seed(seed)
    model = model_class(mean, scale)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.003)
    rng = np.random.default_rng(seed)
    # Match the old budget exactly, including its last short batch each epoch.
    budget = len(train[0][1])
    best = np.inf
    for epoch in range(1, EPOCHS+1):
        # Stratified draws keep the five records equally represented in expectation.
        for offset in range(0, budget, BATCH):
            count = min(BATCH, budget-offset)
            choices, counts = np.unique(rng.integers(len(train), size=count), return_counts=True)
            xs, ys = [], []
            for rec, n in zip(choices, counts):
                x, y = train[rec]
                idx = rng.integers(len(y), size=n)
                xs.append(x[idx])
                ys.append(y[idx])
            inputs, targets = torch.cat(xs), torch.cat(ys)
            if training_loss is None:
                loss = (model(inputs)-targets).square().mean()
            else:
                loss = training_loss(model, inputs, targets)
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
            optimizer.step()
        with torch.no_grad():
            val_mse = np.mean([(model(x)-y).square().mean().item() for x,y in val])
        if val_mse < best:
            best, best_epoch = val_mse, epoch
            torch.save(model.state_dict(), dest)
    model.load_state_dict(torch.load(dest, weights_only=True))
    return model.eval(), best_epoch, best


def ridge_design(x):
    return np.column_stack((x.numpy()[:,:,:12].reshape(len(x),-1), np.ones(len(x))))


def fit_ridge(train, val, dest):
    # Scale the record-balanced objective to the same reference sample count
    # as the original ridge penalty grid. The intercept is unpenalized.
    gram, rhs = np.zeros((241,241)), np.zeros((241,3))
    for z, residual in train:
        design = ridge_design(z)
        factor = len(train[0][0]) / (len(train)*len(z))
        gram += factor * (design.T @ design)
        rhs += factor * (design.T @ residual)
    penalty = np.eye(241)
    penalty[-1,-1] = 0
    validation = [(ridge_design(z), residual) for z,residual in val]
    best = np.inf
    for alpha in (1.,10.,100.,1000.,10000.,100000.):
        w = np.linalg.solve(gram+alpha*penalty, rhs)
        mse = np.mean([np.mean((x@w-y)**2) for x,y in validation])
        if mse < best:
            best, chosen, weights = mse, alpha, w
    np.savez(dest, weights=weights, alpha=chosen)
    return weights, chosen, best


def main():
    OUT.mkdir(exist_ok=True)
    recs = {name:Recording(name) for name in (NAME,*RECORDS)}
    source = recs[NAME]
    parts, splits, manifest = {}, {}, []
    for name, rec in recs.items():
        n = len(rec.grid)
        cut = n*4//5
        ranges = [(0,cut),(cut,n)] if name!=NAME else [(0,10000),(10000,13500)]
        indices = [rec.origins(lo,hi,200 if name==NAME else FRAMES) for lo,hi in ranges]
        assert indices[0][-1]+STEPS < indices[1][0]-(FRAMES-1)
        splits[name] = [rec.part(ticks) for ticks in indices]
        for role,(lo,hi),ids in zip(('train','val'),ranges,indices):
            manifest.append((name,role,lo,hi,len(ids),ids[0],ids[-1]))
        ticks = rec.origins(13500,25000,200) if name==NAME else rec.origins(0,n,whole_record=True)
        parts[name] = ticks, *rec.part(ticks)
    assert [len(y) for _,y in splits[NAME]] == [9795,3295]
    raw=splits[NAME][0][0][:,:,:3]
    threshold=np.quantile(np.sqrt(np.mean(np.sum(raw**2,axis=2),axis=1)), .25)
    blend=float(np.load(UPDATE/'settings.npz')['blend'])
    pd.DataFrame(manifest,columns=['record','role','first_tick','stop_tick','n','first_origin','last_origin']).to_csv(OUT/'splits.csv',index=False)
    rows, configs=[], []
    for held in RECORDS:
        folder=OUT/held
        folder.mkdir(exist_ok=True)
        names=[NAME,*(n for n in RECORDS if n!=held)]
        assert held not in names
        train_raw,val_raw=([splits[n][k] for n in names] for k in (0,1))
        mean,scale=balanced_scale(train_raw)
        np.savez(folder/'scale.npz', mean=mean, scale=scale, training=names, threshold=threshold, blend=blend)
        def tensors(raw):
            return [(standardize(x,mean,scale),torch.from_numpy(y)) for x,y in raw]
        train,val=tensors(train_raw),tensors(val_raw)
        def ridge_data(data,raw):
            return [(z,y-x[:,-1,:3]) for (z,_),(x,y) in zip(data,raw)]
        ridge,alpha,loss=fit_ridge(ridge_data(train,train_raw),ridge_data(val,val_raw),folder/'ridge.npz')
        configs.append((held,'C',0,alpha,loss))
        models={}
        for seed in SEEDS:
            model,epoch,loss=fit_mlp(train,val,mean,scale,seed,folder/f'MLP_{seed}.pt')
            models[seed]=model
            configs.append((held,'B',seed,epoch,loss))
        for name in (held,NAME):
            ticks,x,y=parts[name]
            z=standardize(x,mean,scale)
            current=x[:,-1,:3]
            groups=recs[name].groups(ticks,threshold)
            predictions={'hold':current, 'C':current+ridge_design(z)@ridge}
            with np.load(ARCHIVE/('test.npz' if name==NAME else f'{name}.npz')) as prev:
                np.testing.assert_array_equal(ticks,np.rint(prev['t']*100))
                np.testing.assert_array_equal(y,prev['target'])
                for seed in SEEDS:
                    predictions[f'A_{seed}']=prev[f'MLP_prior_{seed}']
                    predictions[f'online_{seed}']=prev[f'GRU_adapted_{seed}']
                    with torch.no_grad():
                        predictions[f'B_{seed}']=models[seed](z).numpy()
            np.savez_compressed(folder/f'pred_{name}.npz',ticks=ticks,target=y,
                                **{f'group_{g}':m for g,m in groups.items()},**predictions)
            for seed in SEEDS:
                online=predictions[f'online_{seed}']
                forecasts={'online':online,'hold':current}
                for group in ('A','B','C'):
                    frozen=predictions['C' if group=='C' else f'{group}_{seed}']
                    forecasts[group]=frozen
                    forecasts[group+'+GRU']=frozen+blend*(online-frozen)
                for tag,p in forecasts.items():
                    assert np.isfinite(p).all()
                    for g,m in groups.items():
                        if m.any():
                            rmse=np.mean((p[m].astype(float)-y[m])**2)**.5
                            rows.append((held,name,g,int(m.sum()),seed,tag,rmse))
        print('Finished fold',held,flush=True)
    df=pd.DataFrame(rows,columns=['held','record','group','n','seed','method','rmse'])
    df.to_csv(OUT/'metrics.csv',index=False)
    summary=df.groupby(['held','record','group','n','method']).rmse.mean().unstack()
    summary.to_csv(OUT/'summary.csv')
    pd.DataFrame(configs,columns=['held','method','seed','epoch_or_alpha','balanced_val_mse']).to_csv(OUT/'selection.csv',index=False)
    print(summary.reset_index().query("held==record and group=='all'").round(5).to_string(index=False))


if __name__=='__main__':
    main()
