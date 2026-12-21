"""Condition the original frozen MLP's inertial features on both leg histories."""
import argparse
import copy
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
import torch
from scipy.spatial.transform import Rotation
from torch import nn

from attitude_compensated_rolling import masks_for
from attitude_forecast import DT, OUT as BASE, angle_errors, orientation, rotation_target
from attitude_output_correction import replay_online
from calibrate_multiscene import segment
from classic_benchmarks import DeltaMLP
from experiment import SEEDS
from generalization import RECORDS
from heterogeneous_branches import gru_encoder
from learn_dynamic_share import recent_share, OUT as ROLLING
from offline_multiscene import Recording, standardize, OUT as FOLDS, BATCH, EPOCHS
from protocol import NAME, ROOT
from residual_forecast import FRAMES, STEPS, OUT as RESIDUAL
from update_gates import OUT as UPDATE

OUT = ROOT/'attitude_leg_modulation_results'
BOUND = 0.25


class LegModulation(nn.Module):
    def __init__(self, base):
        super().__init__()
        self.base = base.requires_grad_(False)
        self.leg = nn.Sequential(nn.Linear(3*(2*FRAMES-1),8), nn.Tanh())
        self.scale = nn.Linear(32,16)
        nn.init.zeros_(self.scale.weight)
        nn.init.zeros_(self.scale.bias)

    @torch.no_grad()
    def prepare(self, z, diff_rms):
        q = z[:,:,6:12]
        diff = (q[:,1:]-q[:,:-1])/diff_rms
        legs = [torch.cat((q[:,:,side].flatten(1),diff[:,:,side].flatten(1)),dim=1)
                for side in (slice(0,3),slice(3,6))]
        first = self.base.delta[1]
        imu_weights = first.weight.view(16,FRAMES,14)[:,:,:6].reshape(16,-1)
        inertial = nn.functional.linear(z[:,:,:6].flatten(1),imu_weights)
        full = first(z.flatten(1))
        current = z[:,-1,:3]*self.base.sd+self.base.mu
        return current,full,inertial,*legs

    def forward(self,current,full,inertial,left,right):
        context = torch.cat((inertial.tanh(),self.leg(left),self.leg(right)),dim=1)
        gain = BOUND*self.scale(context).tanh()
        # Add only the change to the original pre-activation. Gain zero restores
        # even the floating-point evaluation order of the original model.
        h = self.base.delta[2](full+gain*inertial)
        h = self.base.delta[4](self.base.delta[3](h))
        return (current+self.base.delta[5](h)).double()


class SplitTimeLegModulation(LegModulation):
    """Apply a shared leg encoder and modulation head separately to each half."""
    def __init__(self, base):
        super().__init__(base)
        self.leg = nn.Sequential(nn.Linear(6*(FRAMES//2),8), nn.Tanh())

    @torch.no_grad()
    def prepare(self,z,diff_rms):
        q = z[:,:,6:12]
        # Assign each difference to its later sample. The first has no predecessor.
        diff = torch.cat((torch.zeros_like(q[:,:1]),q.diff(dim=1)/diff_rms),dim=1)
        weights = self.base.delta[1].weight.reshape(16,FRAMES,14)[:,:,:6]
        imu,legs = [],[]
        for block in (slice(0,FRAMES//2),slice(FRAMES//2,FRAMES)):
            imu.append(nn.functional.linear(z[:,block,:6].flatten(1),weights[:,block].reshape(16,-1)))
            sides = [torch.cat((q[:,block,side].flatten(1),diff[:,block,side].flatten(1)), dim=1)
                     for side in (slice(0,3),slice(3,6))]
            legs.append(torch.stack(sides,dim=1))
        current = z[:,-1,:3]*self.base.sd+self.base.mu
        return current,self.base.delta[1](z.flatten(1)),torch.stack(imu,dim=1),torch.stack(legs,dim=1)

    def forward(self,current,full,inertial,legs):
        context = torch.cat((inertial.tanh(),self.leg(legs).flatten(2)),dim=2)
        gain = BOUND*self.scale(context).tanh()
        h = self.base.delta[2](full+(gain*inertial).sum(dim=1))
        h = self.base.delta[4](self.base.delta[3](h))
        return (current+self.base.delta[5](h)).double()


def online_setup():
    splits = pd.read_csv(FOLDS/'splits.csv').set_index(['record','role'])
    with np.load(RESIDUAL/'scale.npz') as sc, np.load(UPDATE/'settings.npz') as update:
        cfg = dict(mu=sc['mu'],sd=sc['sd'],scales=update['scales'],
                   floor=float(update['floor']),penalty=float(update['penalty']))
    x = segment(NAME,splits.loc[NAME,'train'])[1]
    source = dict(z=standardize(x,cfg['mu'],cfg['sd']).numpy(),current=x[:,-1,:3])
    encoders = {s:gru_encoder(s,BASE) for s in SEEDS}
    hscale = {s:np.sqrt((enc(source)[0]**2).mean(0)).clip(1e-6) for s,enc in encoders.items()}
    return splits,(encoders,hscale,cfg)


def training_streams(names,fold,mu,sd,splits,setup):
    streams = {}
    for name in names:
        for role in ('train','val'):
            row = splits.loc[name,role]
            ticks,x,_ = segment(name,row)
            assert ticks[-1]+STEPS < row.stop_tick
            online = replay_online(x,ticks,name,*setup)
            y = rotation_target(name,ticks)
            due = ticks+STEPS
            streams[name,role] = dict(
                z=standardize(x,mu,sd), y=torch.from_numpy(y), ticks=ticks,
                q=torch.from_numpy(Rotation.from_rotvec(DT*y).as_quat()),
                online={s:torch.from_numpy(o) for s,o in online.items()},
                lo=torch.from_numpy(np.searchsorted(due,ticks-fold.ticks)),
                hi=torch.from_numpy(np.searchsorted(due,ticks)))
    return streams


def rolling(frozen,online,y,lo,hi,base):
    # Differentiate through the same closed-form causal weight as recent_share.
    delta = online-frozen
    def totals(v):
        prefix = torch.cat((v.new_zeros(1),v.cumsum(0)))
        return prefix[hi]-prefix[lo]
    cross = totals((delta*(y-frozen)).sum(1))
    energy = totals(delta.square().sum(1))
    w = torch.where(energy>1e-12,cross/energy.clamp_min(1e-12),base)
    return w.clamp(0.,1.)


def angle_sq(rate,truth):
    # Unit quaternion of the relative forecast. Chord distance is stable at 0.
    v = DT*rate/2
    half_angle = torch.linalg.vector_norm(v,dim=1,keepdim=True)
    q = torch.cat((v*torch.sinc(half_angle/np.pi),half_angle.cos()),dim=1)
    signed_truth = torch.where((q*truth).sum(1,keepdim=True)<0,-truth,truth)
    chord = torch.linalg.vector_norm(q-signed_truth,dim=1)
    return (4*torch.rad2deg(torch.asin(chord/2))).square()


def loss(model,stream,seed,fold,first,last,verify=False):
    # Include the entire feedback lookback for every scored origin, even when
    # training on short blocks. RLS outputs were replayed once from stream start.
    begin = int(stream['lo'][first])
    scored = slice(first,last)
    context = slice(begin,last)
    f = model(*(v[context] for v in stream['features']))
    o = stream['online'][seed][context]
    y = stream['y'][context]
    w = rolling(f,o,y,stream['lo'][scored]-begin,stream['hi'][scored]-begin,fold.base)
    offset = first-begin
    fused = f[offset:] + w[:,None]*(o-f)[offset:]
    sq = angle_sq(fused,stream['q'][scored])
    if verify:
        expected = recent_share(stream['ticks'][context],f.numpy(),o.numpy(),y.numpy(),
                                fold.base,fold.ticks)[offset:]
        np.testing.assert_allclose(w.numpy(),expected,atol=1e-8,rtol=0)
        error = Rotation.from_rotvec(fused.numpy()*DT).inv()*Rotation.from_rotvec(y[offset:].numpy()*DT)
        np.testing.assert_allclose(sq.numpy(),np.rad2deg(error.magnitude())**2,atol=1e-10)
    return sq.mean()


def train(model,streams,names,seed,fold,diff_rms,out):
    for part in streams.values():
        part['features'] = model.prepare(part['z'],diff_rms)
        if 'z_rate_offset' in part:
            part['features'][0][:,2] += part['z_rate_offset']
    with torch.no_grad():
        probe = streams[NAME,'val']
        expected = model.base(probe['z'])
        if 'z_rate_offset' in probe:
            expected[:,2] += probe['z_rate_offset']
        torch.testing.assert_close(model(*probe['features']),expected.double(),
                                   rtol=0,atol=1e-6 if 'z_rate_offset' in probe else 0)
        loss(model,probe,seed,fold,710,966,verify=True)
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params,lr=.003)
    rng = np.random.default_rng(seed)
    budget = len(streams[NAME,'train']['y'])
    history = []
    best = np.inf
    for epoch in range(EPOCHS+1):
        if epoch:
            for start in range(0,budget,BATCH):
                n = min(BATCH,budget-start)
                part = streams[names[rng.integers(len(names))],'train']
                first = rng.integers(len(part['y'])-n+1)
                objective = loss(model,part,seed,fold,first,first+n)
                optimizer.zero_grad()
                objective.backward()
                nn.utils.clip_grad_norm_(params,1.)
                optimizer.step()
        with torch.no_grad():
            scores = []
            for name in names:
                part = streams[name,'val']
                mse = loss(model,part,seed,fold,0,len(part['y']),verify=epoch==EPOCHS)
                scores.append(mse.sqrt().item())
            val = np.mean(scores)
        assert np.isfinite(val)
        history.append((fold.held,seed,epoch,val))
        if val<best:
            best,chosen = val,epoch
            selected = copy.deepcopy(model.state_dict())
    model.load_state_dict(selected)
    torch.save(dict(weights=selected,epoch=chosen,diff_rms=diff_rms,training=names),
               out/f'{fold.held}_{seed}.pt')
    return history


def train_fold(held,model_class,out):
    fold = next(f for f in pd.read_csv(ROLLING/'settings.csv').itertuples() if f.held==held)
    with np.load(FOLDS/held/'scale.npz') as scale:
        names = scale['training'].tolist()
        mu,sd = scale['mean'],scale['scale']
    assert set(names) == {NAME,*RECORDS}-{held}
    splits,setup = online_setup()
    streams = training_streams(names,fold,mu,sd,splits,setup)
    ms = [streams[n,'train']['z'][:,:,6:12].diff(dim=1).square().mean((0,1)) for n in names]
    diff_rms = torch.stack(ms).mean(0).sqrt().clamp_min(1e-6)
    rows = []
    for seed in SEEDS:
        torch.manual_seed(seed)
        base = DeltaMLP(mu,sd)
        base.load_state_dict(torch.load(BASE/held/f'MLP_{seed}.pt',weights_only=True))
        rows.extend(train(model_class(base),streams,names,seed,fold,diff_rms,out))
        print('Fitted',held,seed,flush=True)
    return rows


def train_all(model_class=LegModulation,out=OUT):
    from functools import partial
    out.mkdir(exist_ok=True)
    with ProcessPoolExecutor(max_workers=len(RECORDS)) as pool:
        rows = [r for run in pool.map(partial(train_fold,model_class=model_class,out=out),RECORDS) for r in run]
    pd.DataFrame(rows,columns=['held','seed','epoch','val_rmse_deg']).to_csv(out/'training.csv',index=False)


def evaluate(model_class=LegModulation,out=OUT):
    from attitude_fusion_decomposition import pointwise

    events = pd.read_csv(ROOT/'sensor_contribution_results/events.csv')
    _,setup = online_setup()
    rows,selection = [],[]
    settings = pd.read_csv(ROLLING/'settings.csv')
    for fold in settings.itertuples():
        held = fold.held
        rec = Recording(held)
        with np.load(BASE/held/f'forecast_{held}.npz') as saved:
            ticks = saved['ticks']
            truth = Rotation.from_quat(saved['target_xyzw'])
            original = {s:Rotation.from_quat(saved[f'rolling_xyzw_{s}']) for s in SEEDS}
            shares = {s:saved[f'online_share_{s}'] for s in SEEDS}
        start = orientation(held)[ticks]
        target = rotation_target(held,ticks)
        np.testing.assert_allclose((truth.inv()*orientation(held)[ticks+STEPS]).magnitude(),0,atol=1e-12)
        x,_ = rec.part(ticks)
        online = replay_online(x,ticks,held,*setup)
        with np.load(FOLDS/held/'scale.npz') as sc:
            mu,sd = sc['mean'],sc['scale']
            masks = masks_for(rec,ticks,float(sc['threshold']),events.query('held==@held'))
        z = standardize(x,mu,sd)
        trace = dict(ticks=ticks)
        for seed in SEEDS:
            state = torch.load(out/f'{held}_{seed}.pt',weights_only=True)
            assert set(state['training'])=={NAME,*RECORDS}-{held}
            model = model_class(DeltaMLP(mu,sd)).eval()
            model.load_state_dict(state['weights'])
            checkpoint = torch.load(BASE/held/f'MLP_{seed}.pt',weights_only=True)
            for key,value in model.base.state_dict().items():
                torch.testing.assert_close(value,checkpoint[key],rtol=0,atol=0)
            selection.append((held,seed,state['epoch']))
            with torch.inference_mode():
                frozen = model.base(z).numpy().astype(float)
                changed = model(*model.prepare(z,state['diff_rms'])).numpy()
            o = online[seed]
            w0 = recent_share(ticks,frozen,o,target,fold.base,fold.ticks)
            np.testing.assert_allclose(w0,shares[seed],rtol=0,atol=1e-8)
            w = recent_share(ticks,changed,o,target,fold.base,fold.ticks)
            mid = len(ticks)//2
            perturbed = target.copy()
            perturbed[mid:] += 1.
            safe = ticks<=ticks[mid]+STEPS
            check = recent_share(ticks,changed,o,perturbed,fold.base,fold.ticks)
            np.testing.assert_array_equal(check[safe],w[safe])
            q0,old = pointwise(frozen,o,target,w0,start,truth)
            assert (q0.inv()*original[seed]).magnitude().max()<1e-8
            _,swap = pointwise(changed,o,target,w0,start,truth)
            pred,new = pointwise(changed,o,target,w,start,truth)
            trace[f'rolling_xyzw_{seed}'] = pred.as_quat()
            trace[f'online_share_{seed}'] = w
            single = [angle_errors(start*Rotation.from_rotvec(DT*v),truth)[:,0]**2
                      for v in (frozen,changed)]
            for group,mask in masks.items():
                if not mask.any():
                    continue
                def rmse(squared):
                    return np.sqrt(squared[mask].mean())
                before,after = rmse(old['angle_sq']),rmse(new['angle_sq'])
                rows.append(dict(
                    held=held,seed=seed,group=group,n=int(mask.sum()),original=before,
                    original_share=rmse(swap['angle_sq']),modulated=after,delta=after-before,
                    frozen_before=rmse(single[0]),frozen_after=rmse(single[1]),
                    swap_frozen_term=(swap['frozen_term']-old['frozen_term'])[mask].mean(),
                    swap_cross=(swap['cross']-old['cross'])[mask].mean(),
                    reweight_mse=(new['tangent_mse']-swap['tangent_mse'])[mask].mean()))
        np.savez_compressed(out/f'forecast_{held}.npz',**trace)
        print('Verified and scored',held,flush=True)
    pd.DataFrame(selection,columns=['held','seed','epoch']).to_csv(out/'selection.csv',index=False)
    df = pd.DataFrame(rows)
    previous = pd.read_csv(ROOT/'attitude_compensated_rolling_results/metrics.csv')
    check = df.merge(previous,on=['held','group','n','seed'],suffixes=('','_ref'),validate='one_to_one')
    assert len(check)==len(df)==len(previous)
    np.testing.assert_allclose(check.original,check.original_ref,atol=1e-7,rtol=0)
    np.testing.assert_allclose(check.frozen_before,check.concat_frozen,atol=1e-7,rtol=0)
    df.to_csv(out/'metrics.csv',index=False)
    records = df.drop(columns='seed').groupby(['held','group','n']).mean()
    records.to_csv(out/'by_record.csv')
    summary = records.groupby('group').mean()
    summary['records_improved'] = records.delta.lt(-1e-10).groupby('group').sum()
    summary['records'] = records.groupby('group').size()
    summary.to_csv(out/'summary.csv')
    print(summary.round(6).to_string())


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--replay-only',action='store_true')
    parser.add_argument('--split-time', action='store_true')
    args = parser.parse_args()
    model_class = SplitTimeLegModulation if args.split_time else LegModulation
    out = ROOT/'attitude_split_time_leg_results' if args.split_time else OUT
    if not args.replay_only:
        train_all(model_class,out)
    evaluate(model_class,out)
