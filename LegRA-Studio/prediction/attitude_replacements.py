"""E10. Fixed-protocol replacements for the frozen and independent E8-P branches."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations, product
from functools import partial
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from scipy.spatial.transform import Rotation
from torch import nn

from attitude_forecast import DT, OUT as BASE, rotation_target, orientation
from attitude_leg_modulation import (LegModulation, OUT as LEG, online_setup, train, training_streams,
                                     replay_online)
from attitude_paper_comparison import (FOLDS, NAME, RECORDS, ROOT, SEEDS, fit, make_part,
                                        offline_forecast, segment)
from offline_multiscene import Recording, balanced_scale, fit_mlp, standardize
from learn_dynamic_share import recent_share
from attitude_network_ablation import (OUT as E9, BANK, settings, validate_metadata, distance,
                                       pack_probability, compact_probability, midpoint_correction, aggregate)
from attitude_gaussian_risk import OUT as E8, fit_gaussian, gaussian_actions, predict, RIDGE
from attitude_relative_risk import CORE, E6, PAPER, build, risk_inputs, slices_for, sensors, audit

OUT = ROOT/'attitude_replacement_results'
# graph_slstm was added after inspecting the five replacements. Report as exploratory.
METHODS = ('baseline','attention','slstm','both','graph','mamba','graph_slstm')


class ScalarLSTM(nn.Module):
    """Single dense-head sLSTM recurrence, same 27 units and 4512 parameters as our LSTM.

    Exponential input gate, sigmoid forget gate. Use a running log scale for
    both cell and normalizer as in xLSTM (Beck et al., NeurIPS 2024).
    """
    def __init__(self):
        super().__init__()
        self.input = nn.Linear(12,108)
        self.recurrent = nn.Linear(27,108)
        for param in (*self.input.parameters(),*self.recurrent.parameters()):
            nn.init.uniform_(param,-27**-.5,27**-.5)
        self.head = nn.Linear(27,3)

    def forward(self, x):
        h = c = n = x.new_zeros((len(x),27))
        scale = x.new_full(h.shape,-torch.inf)
        for projected in self.input(x.transpose(0,1).contiguous()).unbind(0):
            i,f,z,o = (projected+self.recurrent(h)).chunk(4,-1)
            carry = scale+F.logsigmoid(f)
            scale = torch.maximum(i,carry)
            add,keep = (i-scale).exp(),(carry-scale).exp()
            c = keep*c+add*z.tanh()
            n = keep*n+add
            h = o.sigmoid()*(c/n)
        return self.head(h)


class SelectiveSSM(nn.Module):
    """One small pre-norm Mamba-1 block. Only its last output is requested."""
    def __init__(self):
        super().__init__()
        self.embed = nn.Linear(12,22)
        self.norm = nn.RMSNorm(22,eps=1e-5)
        self.expand = nn.Linear(22,88,bias=False)
        self.local = nn.Conv1d(44,44,4,groups=44,padding=3)
        self.controls = nn.Linear(44,14,bias=False)
        self.step = nn.Linear(2,44)
        dt = torch.empty(44).uniform_(np.log(.001),np.log(.1)).exp()
        nn.init.uniform_(self.step.weight,-2**-.5,2**-.5)
        with torch.no_grad():
            self.step.bias.copy_(dt.expm1().log())
        self.decay = nn.Parameter(torch.arange(1,7,dtype=torch.float32).log().repeat(44,1))
        self.skip = nn.Parameter(torch.ones(44))
        self.contract = nn.Linear(44,22,bias=False)
        self.head = nn.Linear(22,3)

    @staticmethod
    def terminal(x,dt,b,a):
        # Unroll the selective scan analytically, summing dt strictly AFTER each input.
        tail = dt[:,1:].flip(1).cumsum(1).flip(1)
        remaining = F.pad(tail,(0,0,0,1))
        decay = (remaining.unsqueeze(-1)*a).exp()
        return (decay*(dt*x).unsqueeze(-1)*b.unsqueeze(2)).sum(1)

    def forward(self,x):
        token = self.embed(x)
        u,gate = self.expand(self.norm(token)).chunk(2,-1)
        u = F.silu(self.local(u.transpose(1,2))[:,:,:x.shape[1]].transpose(1,2))
        dt,b,c = self.controls(u).split((2,6,6),dim=-1)
        h = self.terminal(u,F.softplus(self.step(dt)),b,-self.decay.exp())
        y = (c[:,-1,None,:]*h).sum(-1)+self.skip*u[:,-1]
        return self.head(token[:,-1]+self.contract(y*F.silu(gate[:,-1])))


class GraphBase(nn.Module):
    """Two three-joint chains leading to the IMU node, with typed local messages."""
    def __init__(self,mu,sd):
        super().__init__()
        self.register_buffer('mu',torch.tensor(mu[:3],dtype=torch.float32))
        self.register_buffer('sd',torch.tensor(sd[:3],dtype=torch.float32))
        self.imu = nn.Linear(120,16,bias=False)
        self.joint = nn.Linear(20,16)
        self.identity = nn.Parameter(torch.randn(2,3,16)*.02)
        self.messages = nn.ModuleList(nn.Linear(3*16,16) for _ in range(2))
        self.to_body = nn.Linear(32,16)
        self.head = nn.Sequential(nn.ReLU(),nn.Linear(16,16),nn.ReLU(),nn.Linear(16,3))

    def features(self,x):
        u = self.imu(x[:,:,:6].flatten(1))
        nodes = self.joint(x[:,:,6:12].transpose(1,2)).reshape(-1,2,3,16)+self.identity
        for message in self.messages:
            prox = F.pad(nodes[:,:,:-1],(0,0,1,0))
            dist = F.pad(nodes[:,:,1:],(0,0,0,1))
            nodes = nodes+F.silu(message(torch.cat((prox,nodes,dist),dim=-1)))
        full = u+self.to_body(nodes[:,:,0].flatten(1))
        return full,u,nodes

    def forward(self,x):
        h,_,_ = self.features(x)
        return x[:,-1,:3]*self.sd+self.mu+self.head(h)


def partitions():
    return [*combinations(RECORDS,1),*combinations(RECORDS,2)]


def split(excluded):
    names = [NAME]+[n for n in RECORDS if n not in excluded]
    assert len(set(excluded))==len(excluded) in (1,2) and set(excluded)<=set(RECORDS)
    bounds = pd.read_csv(FOLDS/'splits.csv').set_index(['record','role'])
    if len(excluded)==1:
        with np.load(FOLDS/excluded[0]/'scale.npz') as sc:
            assert set(names)==set(sc['training'])
            names = sc['training'].tolist()
            mu,sd = sc['mean'],sc['scale']
    else:
        mu,sd = balanced_scale([segment(n,bounds.loc[n,'train'])[1:] for n in names])
    return names,bounds,mu,sd


def targets(excluded,bounds):
    if len(excluded)==1:
        held = excluded[0]
        with np.load(BASE/held/f'forecast_{held}.npz') as f:
            t = f['ticks']
        yield held,held,t,Recording(held).part(t)[0]
    else:
        for held,donor in (excluded,excluded[::-1]):
            row = bounds.loc[donor,'train']
            t,x,_ = segment(donor,row)
            assert t[0]-19>=row.first_tick and t[-1]+5<row.stop_tick
            yield held,donor,t,x


def forecast_path(branch,held,donor,seed):
    folder = 'outer' if held==donor else 'reference'
    return OUT/branch/folder/f'{held}_{donor}_{seed}.npz'


def save_rate(branch,held,donor,seed,t,rate,names,epoch,**fields):
    assert set(names)=={NAME,*RECORDS}-{held,donor}
    assert rate.shape==(len(t),3) and np.isfinite(rate).all()
    original = BASE/held/f'forecast_{held}.npz' if donor==held else CORE/f'{held}_{donor}_{seed}.npz'
    with np.load(original) as ref:
        np.testing.assert_array_equal(t,ref['ticks'])
        if donor!=held:
            validate_metadata(ref,held,donor,seed,RECORDS)
    np.savez_compressed(forecast_path(branch,held,donor,seed),rate=rate,ticks=t,
                        outer=held,donor=donor,seed=seed,fit_names=names,epoch=epoch,**fields)


def fit_temporal(excluded,branch):
    torch.set_num_threads(1)
    names,bounds,mu,sd = split(excluded)
    parts = {}
    for name,role in product(names,('train','val')):
        row = bounds.loc[name,role]
        t,x,_ = segment(name,row)
        assert t[0]-19>=row.first_tick and t[-1]+5<row.stop_tick
        parts[name,role] = make_part(name,t,x,mu,sd)
    held_parts = [(h,d,make_part(d,t,x,mu,sd)) for h,d,t,x in targets(excluded,bounds)]
    label = '__'.join(excluded)
    rows = []
    for seed in SEEDS:
        model,epoch,curve = fit('lstm',label,seed,None,'cpu',training=(names,parts),
                                direct_factory=ScalarLSTM if branch=='slstm' else SelectiveSSM)
        assert epoch==1+np.argmin(np.asarray(curve)[:,1])
        count = sum(p.numel() for p in model.parameters())
        torch.save(dict(weights=model.state_dict(),training=names,epoch=epoch),
                   OUT/branch/f'{label}_{seed}.pt')
        for h,d,part in held_parts:
            rate = offline_forecast(model,'lstm',part)
            save_rate(branch,h,d,seed,part[-1],rate,names,epoch,curve=curve)
        rows.append(dict(excluded=label,seed=seed,epoch=epoch,params=count,
                         val_rmse=curve[epoch-1][1],outer=len(excluded)==1))
        print(branch,label,seed,epoch,flush=True)
    return rows


def train_all(branch,workers):
    for folder in ('outer','reference'):
        (OUT/branch/folder).mkdir(parents=True,exist_ok=True)
    func = partial(fit_temporal if branch in ('slstm','mamba') else fit_frozen,branch=branch)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        rows = [r for results in pool.map(func,partitions()) for r in results]
    assert len(rows)==45
    pd.DataFrame(rows).to_csv(OUT/branch/'selection.csv',index=False)


class CrossBase(nn.Module):
    """One inertial query, four historical sensor tokens, two 8-D attention heads."""
    def __init__(self,mu,sd):
        super().__init__()
        self.register_buffer('mu',torch.tensor(mu[:3],dtype=torch.float32))
        self.register_buffer('sd',torch.tensor(sd[:3],dtype=torch.float32))
        self.tokens = nn.ModuleList(nn.Linear(60,16,bias=False) for _ in range(4))
        self.query = nn.Linear(32,16)
        self.key = nn.Linear(16,16,bias=False)
        self.value = nn.Linear(16,16,bias=False)
        self.bias = nn.Parameter(torch.zeros(16))
        self.head = nn.Sequential(nn.ReLU(),nn.Linear(16,16),nn.ReLU(),nn.Linear(16,3))

    def features(self,x):
        tokens = torch.stack([layer(x[:,:,3*i:3*i+3].flatten(1))
                              for i,layer in enumerate(self.tokens)],1)
        q = self.query(tokens[:,:2].flatten(1)).reshape(-1,2,1,8)
        k = self.key(tokens).reshape(-1,4,2,8).transpose(1,2)
        v = self.value(tokens).reshape(-1,4,2,8).transpose(1,2)
        w = ((q*k).sum(-1)*8**-.5).softmax(dim=-1)
        parts = w.unsqueeze(-1)*v
        inertial = parts[:,:,:2].sum(2).flatten(1)
        full = parts.sum(2).flatten(1)+self.bias
        return full,inertial,w

    def forward(self,x):
        h,_,_ = self.features(x)
        return x[:,-1,:3]*self.sd+self.mu+self.head(h)


class CrossLeg(LegModulation):
    """Keep the existing bounded leg modulation on the weighted inertial values."""
    @torch.no_grad()
    def prepare(self,z,diff_rms):
        q = z[:,:,6:12]
        diff = q.diff(dim=1)/diff_rms
        full,inertial,_ = self.base.features(z)
        legs = [torch.cat((q[:,:,s].flatten(1),diff[:,:,s].flatten(1)),dim=1)
                for s in (slice(0,3),slice(3,6))]
        return z[:,-1,:3]*self.base.sd+self.base.mu,full,inertial,*legs

    def forward(self,current,full,inertial,left,right):
        context = torch.cat((inertial.tanh(),self.leg(left),self.leg(right)),dim=1)
        gain = .25*self.scale(context).tanh()
        return (current + self.base.head(full+gain*inertial)).double()


def fit_frozen(excluded,branch):
    from tempfile import TemporaryDirectory
    from pathlib import Path
    torch.set_num_threads(1)
    names,bounds,mu,sd = split(excluded)
    label = '__'.join(excluded)
    fold = (next(r for r in settings().itertuples() if r.held==label) if len(excluded)==1
            else SimpleNamespace(held=label,base=1/3,ticks=100))
    _,setup = online_setup()
    streams = training_streams(names,fold,mu,sd,bounds,setup)
    def xy(role):
        return [(streams[n,role]['z'],streams[n,role]['y'].float()) for n in names]
    training,validation = xy('train'),xy('val')
    rms = torch.stack([z[:,:,6:12].diff(dim=1).square().mean((0,1))
                       for z,_ in training]).mean(0).sqrt().clamp_min(1e-6)
    held_parts = []
    for h,d,t,x in targets(excluded,bounds):
        if h==d:
            online = replay_online(x,t,d,*setup)
        else:
            online = {}
            for s in SEEDS:
                with np.load(BANK/f'{h}_{d}_{s}.npz') as f:
                    validate_metadata(f,h,d,s,RECORDS)
                    np.testing.assert_array_equal(f['ticks'],t)
                    online[s] = f['gru']
        held_parts.append((h,d,t,standardize(x,mu,sd),online,rotation_target(d,t)))
    rows = []
    folder = OUT/branch
    for seed in SEEDS:
        with TemporaryDirectory() as tmp:
            base,stage_one,mse = fit_mlp(training,validation,mu,sd,seed,Path(tmp)/'base.pt',
                                         model_class=CrossBase if branch=='attention' else GraphBase)
        torch.manual_seed(seed)
        model = CrossLeg(base)
        hist = train(model,streams,names,seed,fold,rms,folder)
        count = sum(p.numel() for p in model.parameters())
        epoch = min(hist,key=lambda r:r[-1])[2]
        model.eval()
        for h,d,t,z,online,y in held_parts:
            with torch.inference_mode():
                frozen = model(*model.prepare(z,rms)).numpy()
            o = online[seed]
            alpha = recent_share(t,frozen,o,y,fold.base,fold.ticks)
            rate = frozen + alpha[:,None]*(o-frozen)
            # A target due at the current tick cannot change this tick's weight.
            mid = len(t)//2
            altered = y.copy()
            altered[mid:] += 5.
            alt = recent_share(t,frozen,o,altered,fold.base,fold.ticks)
            safe = t<=t[mid]+5
            np.testing.assert_array_equal(alpha[safe],alt[safe])
            save_rate(branch,h,d,seed,t,rate,names,epoch,frozen=frozen,alpha=alpha,
                      stage_one=stage_one,curve=np.asarray([r[-1] for r in hist]))
        rows.append(dict(excluded=label,seed=seed,epoch=epoch,params=count,
                         val_rmse=hist[epoch][-1],outer=len(excluded)==1,
                         stage_one=stage_one,stage_one_mse=mse))
        print(branch,label,seed,stage_one,epoch,flush=True)
    return rows


def combinations_for_scoring(branches):
    return {name:(branches[a],branches[b]) for name,a,b in [
        ('baseline','core','lstm'),('attention','attention','lstm'),
        ('slstm','core','slstm'),('both','attention','slstm'),
        ('graph','graph','lstm'),('mamba','core','mamba'),
        ('graph_slstm','graph','slstm')]}


def read_branch(path,held,donor,seed,t):
    with np.load(path) as f:
        np.testing.assert_array_equal(t,f['ticks'])
        if held!=donor:
            validate_metadata(f,held,donor,seed,RECORDS)
        else:
            assert set(f['fit_names'])=={NAME,*RECORDS}-{held}
            assert (str(f['outer']),str(f['donor']),int(f['seed']))==(held,held,seed)
        return Rotation.from_rotvec(DT*f['rate'])


def calibrate(task):
    held,key = task
    assert key in METHODS[1:]
    logs,parts = [],[]
    bounds = pd.read_csv(FOLDS/'splits.csv').query("role=='train'").set_index('record')
    for donor in settings().held:
        if donor==held:
            continue
        row = bounds.loc[donor]
        q = orientation(donor)
        for seed in SEEDS:
            name = f'{held}_{donor}_{seed}.npz'
            with np.load(CORE/name) as c:
                t = c['ticks']
                validate_metadata(c,held,donor,seed,RECORDS)
                names = c['fit_names']
            assert (t[0],t[-1],len(t))==(row.first_origin,row.last_origin,row.n)
            assert t[0]-19>=row.first_tick and t[-1]+5<row.stop_tick
            paths = dict(core=CORE/name,lstm=E6/'reference'/name,
                         attention=forecast_path('attention',held,donor,seed),
                         slstm=forecast_path('slstm',held,donor,seed),
                         graph=forecast_path('graph',held,donor,seed),
                         mamba=forecast_path('mamba',held,donor,seed))
            a,b = [read_branch(path,held,donor,seed,t)
                   for path in combinations_for_scoring(paths)[key]]
            parts.append(build(t,sensors(donor),a,b,q[t].inv()*q[t+5]))
            logs.append(dict(held=held,donor=donor,seed=seed,n=len(t),training=','.join(names),
                             first_tick=t[0],last_target=t[-1]+5))
    expected = pd.read_csv(E8/'manifest.csv').query('held==@held').reset_index(drop=True)
    pd.testing.assert_frame_equal(pd.DataFrame(logs),expected)
    assert len(parts)==12
    mass = np.concatenate([np.full(len(p.z),1/(len(parts)*len(p.z))) for p in parts])
    x,v,z = [np.concatenate([getattr(p,j) for p in parts]) for j in ('x','v','z')]
    del parts
    model,curve = fit_gaussian(x,v,z,mass)
    assert np.isfinite(curve).all() and np.all(np.diff(curve)<=1e-9)
    np.savez(OUT/f'model_{key}_{held}.npz',**model,objective=curve,ridge=RIDGE,
             donors=[n for n in RECORDS if n!=held],method=key,held=held)
    print('fit risk',held,key,len(curve)-1,flush=True)
    return [dict(method=key,**r) for r in logs]


def fit_risk(workers):
    with ProcessPoolExecutor(max_workers=workers) as pool:
        rows = [r for batch in pool.map(calibrate,product(settings().held,METHODS[1:])) for r in batch]
    assert len(rows)==5*12*(len(METHODS)-1)
    pd.DataFrame(rows).to_csv(OUT/'manifest.csv',index=False)


def model_for(held,key):
    path = E8/f'model_{held}.npz' if key=='baseline' else OUT/f'model_{key}_{held}.npz'
    with np.load(path) as data:
        assert set(data['donors'])==set(RECORDS)-{held} and data['ridge']==RIDGE
        if key!='baseline':
            assert (str(data['held']),str(data['method']))==(held,key)
        return dict(data)


def evaluate(held):
    from classic_benchmarks import DeltaMLP
    torch.set_num_threads(1)
    file = f'forecast_{held}.npz'
    with np.load(BASE/held/file) as ref, np.load(FOLDS/held/'scale.npz') as scale:
        t = ref['ticks']
        start = Rotation.from_quat(ref['start_xyzw'])
        truth = start.inv()*Rotation.from_quat(ref['target_xyzw'])
        mu,sd = scale['mean'],scale['scale']
        names = scale['training'].tolist()
    masks,starts = slices_for(held,t,pd.read_csv(ROOT/'sensor_contribution_results/events.csv'))
    models = {k:model_for(held,k) for k in METHODS}
    checks,rows = [],[]
    trace = dict(ticks=t)
    x,_ = Recording(held).part(t)
    z = standardize(x,mu,sd)
    fold = settings().set_index('held').loc[held]
    _,setup = online_setup()
    online = replay_online(x,t,held,*setup)
    y = rotation_target(held,t)
    np.testing.assert_allclose(y*DT,truth.as_rotvec(),atol=1e-12,rtol=0)
    for seed in SEEDS:
        with np.load(LEG/file) as c, np.load(PAPER/f'lstm_{held}_{seed}.npz') as l, \
             np.load(E8/f'trace_{held}.npz') as old:
            for data in (c,l,old):
                np.testing.assert_array_equal(t,data['ticks'])
            core = start.inv()*Rotation.from_quat(c[f'rolling_xyzw_{seed}'])
            lstm = Rotation.from_quat(l['rel_xyzw'])
            old_weight = old[f'E8_P_core_{seed}']
        s_file = forecast_path('slstm',held,held,seed)
        a_file = forecast_path('attention',held,held,seed)
        slstm = read_branch(s_file,held,held,seed,t)
        attention = read_branch(a_file,held,held,seed,t)
        g_file = forecast_path('graph',held,held,seed)
        graph = read_branch(g_file,held,held,seed,t)
        mamba = read_branch(forecast_path('mamba',held,held,seed),held,held,seed,t)
        # Check frozen branches and rolling shares from the saved checkpoints.
        frozen = {}
        for kind,cls,net,folder,expected in [
                ('mlp',DeltaMLP,LegModulation,LEG,core),
                ('cross',CrossBase,CrossLeg,OUT/'attention',attention),
                ('graph_frozen',GraphBase,CrossLeg,OUT/'graph',graph)]:
            state = torch.load(folder/f'{held}_{seed}.pt',map_location='cpu',weights_only=True)
            assert set(state['training'])==set(names)
            model = net(cls(mu,sd))
            model.load_state_dict(state['weights'])
            with torch.inference_mode():
                f = model(*model.prepare(z,state['diff_rms'])).numpy()
            frozen[kind] = Rotation.from_rotvec(DT*f)
            alpha = recent_share(t,f,online[seed],y,fold.base,fold.ticks)
            combined = f+alpha[:,None]*(online[seed]-f)
            assert distance(expected,Rotation.from_rotvec(DT*combined)).max()<1e-7
            if kind!='mlp':
                with np.load(a_file if kind=='cross' else g_file) as saved:
                    np.testing.assert_allclose(alpha,saved['alpha'],rtol=0,atol=1e-9)
                    np.testing.assert_allclose(f,saved['frozen'],rtol=0,atol=1e-9)
        for method,temporal,reference in [('slstm',ScalarLSTM(),slstm),('mamba',SelectiveSSM(),mamba)]:
            state = torch.load(OUT/method/f'{held}_{seed}.pt',map_location='cpu',weights_only=True)
            assert set(state['training'])==set(names)
            temporal.load_state_dict(state['weights'])
            temporal.eval()
            with torch.inference_mode():
                test = torch.cat([temporal(batch) for batch in z[:,:,:12].contiguous().split(512)]).numpy()
            np.testing.assert_allclose(distance(Rotation.from_rotvec(DT*test),reference),0,rtol=0,atol=1e-7)
        branches = dict(core=core,lstm=lstm,attention=attention,slstm=slstm,graph=graph,mamba=mamba)
        predictions = {**frozen, 'old_core':core, 'new_core':attention,'graph_core':graph,
                       'lstm_alone':lstm, 'slstm_alone':slstm, 'mamba_alone':mamba}
        for key,(a,b) in combinations_for_scoring(branches).items():
            part = build(t,sensors(held),a,b,truth)
            if seed==SEEDS[0]:
                audit(t,sensors(held),a,b,truth,part,starts)
            mean,std = predict(models[key],part.x,part.v)
            original = gaussian_actions(part.angle,mean,std)['E8_P']
            p = compact_probability(pack_probability(models[key]),risk_inputs(t,sensors(held),a,b,truth))
            np.testing.assert_allclose(original,p,rtol=0,atol=1e-10)
            rot = midpoint_correction(a,b,p)
            if key=='baseline':
                np.testing.assert_allclose(old_weight,p,rtol=0,atol=1e-10)
                original = old_weight
            old_form = b * Rotation.from_rotvec(original[:,None]*(b.inv()*a).as_rotvec())
            error = distance(rot,old_form).max()
            assert error<1e-9
            checks.append(dict(held=held,seed=seed,method=key,n=len(t),max_diff_deg=error,
                               probes=1+len(starts) if seed==SEEDS[0] else 0))
            trace[f'{key}_core_{seed}'] = p
            trace[f'{key}_xyzw_{seed}'] = (start*rot).as_quat()
            predictions[key] = rot
            predictions[key+'_mid'] = midpoint_correction(a,b,np.full(len(t),.5))
        squared = {k:distance(pred,truth)**2 for k,pred in predictions.items()}
        for key in METHODS:
            trace[f'{key}_error_{seed}'] = np.sqrt(squared[key])
        for group,mask in masks.items():
            metrics = {k:np.sqrt(v[mask].mean()) for k,v in squared.items()}
            rows.append(dict(held=held,seed=seed,group=group,n=int(mask.sum()),**metrics))
    print('verified',held,len(t),flush=True)
    np.savez_compressed(OUT/f'trace_{held}.npz',**trace)
    return rows,checks


def replay(workers):
    manifest = pd.read_csv(OUT/'manifest.csv')
    for k in METHODS[1:]:
        log = manifest[manifest.method==k].drop(columns='method').reset_index(drop=True)
        pd.testing.assert_frame_equal(log,pd.read_csv(E8/'manifest.csv'))
    with ProcessPoolExecutor(max_workers=workers) as pool:
        batches = list(pool.map(evaluate,settings().held))
    df = pd.DataFrame([r for rows,_ in batches for r in rows])
    checks = pd.DataFrame([r for _,audit_rows in batches for r in audit_rows])
    keys = ['held','seed','group','n']
    old = pd.read_csv(E9/'by_seed.csv').set_index(keys).sort_index()
    paired = df.set_index(keys).sort_index()
    pd.testing.assert_index_equal(old.index,paired.index)
    for prev,new in [('mlp','mlp'),('lstm','lstm_alone'),('rolling','old_core'),
                     ('A','baseline'),('A_mid','baseline_mid')]:
        np.testing.assert_allclose(old[prev],paired[new],rtol=0,atol=1e-9)
    rec,summary = aggregate(df)
    assert len(df)==60 and len(checks)==15*len(METHODS) and summary.loc['all','n']==99591
    assert np.isfinite(summary).all().all()
    df.to_csv(OUT/'by_seed.csv',index=False)
    rec.to_csv(OUT/'by_record.csv',index=False)
    summary.to_csv(OUT/'summary.csv')
    checks.to_csv(OUT/'checks.csv',index=False)
    print(summary[['n',*METHODS]].to_string(float_format=lambda x:f'{x:.6f}'))


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage',choices=('all','attention','slstm','graph','mamba','fit','replay'),default='all')
    parser.add_argument('--workers',type=int,default=5)
    args = parser.parse_args()
    for name in ('slstm','attention','mamba','graph'):
        if args.stage in ('all',name):
            train_all(name,args.workers)
    if args.stage in ('all','fit'):
        fit_risk(min(args.workers,5))
    if args.stage in ('all','replay'):
        replay(min(args.workers,5))
