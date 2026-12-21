"""Offline E10 inference and synchronized sensor capture. Times are in ns."""
import sys
from pathlib import Path
from datetime import datetime
from functools import lru_cache

import numpy as np
import torch
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'prediction'))
import attitude_replacements as e
from attitude_output_correction import similarity, adapt, normalize

SEED = 11
SOURCES = (*e.RECORDS, e.NAME)
FIELDS = ('grid','imu_ns','joint_ns','mode','x','xyzw')
CAPTURES = ROOT/'studio'/'captures'


def original(name):
    if name not in SOURCES:
        raise ValueError('未知记录')
    with np.load(ROOT/'prediction/cache'/f'{name}.npz') as f:
        if not f['ok'].all():
            raise ValueError('数据含无效帧')
        return dict(source=name, xyzw=e.orientation(name).as_quat(), events=[],
                    **{k:f[k] for k in FIELDS[:-1]})


def capture(data, first, last, events, folder=CAPTURES):
    if not 0 <= first <= last < len(data['grid']):
        raise ValueError('采集区间越界')
    folder.mkdir(parents=True, exist_ok=True)
    name = datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    path = folder/f"{data['source']}_{name}.npz"
    marks = [(i-first,s) for i,s in events if first <= i <= last]
    with path.open('xb') as out:
        np.savez_compressed(out, source=data['source'], events=np.array(marks,dtype=str).reshape(-1,2),
                            **{k:data[k][first:last+1] for k in FIELDS})
    return path


def reopen(path):
    with np.load(path, allow_pickle=False) as f:
        d = {k:f[k] for k in FIELDS}
        d.update(source=str(f['source']), events=[(int(i),str(s)) for i,s in f['events']])
    n = len(d['grid'])
    if (not n or d['source'] not in SOURCES or d['x'].shape!=(n,14)
            or d['xyzw'].shape!=(n,4) or any(d[k].shape!=(n,) for k in FIELDS[:4])
            or not np.all(np.diff(d['grid'])==10_000_000)
            or any(not 0 <= i < n for i,_ in d['events'])
            or not np.isfinite(d['x']).all() or not np.isfinite(d['xyzw']).all()
            or any((d[k]>d['grid']).any() for k in ('imu_ns','joint_ns'))):
        raise ValueError('采集文件格式或时间戳异常')
    return d


@lru_cache(maxsize=1)
def setup():
    return e.online_setup()[1]


@torch.inference_mode()
def infer(d):
    """Output indexed by target tick. Reset RLS and delayed histories per clip."""
    torch.set_num_threads(1)
    q = Rotation.from_quat(d['xyzw'])
    n = len(q)
    if n < 31:
        return {}
    held = d['source'] if d['source'] in e.RECORDS else e.RECORDS[0]
    t = np.arange(19,n-5)
    x = d['x'][t[:,None]+np.arange(-19,1)]
    truth = q[t].inv()*q[t+5]
    y = truth.as_rotvec()/e.DT
    enc, scales, cfg = setup()
    data = dict(z=e.standardize(x,cfg['mu'],cfg['sd']).numpy(), current=x[:,-1,:3], y=y,t=t/100)
    h,prior = enc[SEED](data)
    context = similarity(data,cfg['scales'],5)
    _,online = adapt(data,normalize(h,scales[SEED]),prior,context,cfg['floor'],cfg['penalty'],5)
    with np.load(e.FOLDS/held/'scale.npz') as f:
        mu,sd = f['mean'],f['scale']
    z = e.standardize(x,mu,sd)
    graph = e.CrossLeg(e.GraphBase(mu,sd))
    temporal = e.ScalarLSTM()
    for kind,model in [('slstm',temporal),('graph',graph)]:
        state = torch.load(e.OUT/kind/f'{held}_{SEED}.pt',map_location='cpu',weights_only=True)
        model.load_state_dict(state['weights'])
        model.eval()
    frozen = graph(*graph.prepare(z,state['diff_rms'])).numpy()
    fold = e.settings().set_index('held').loc[held]
    alpha = e.recent_share(t,frozen,online,y,fold.base,fold.ticks)
    a = Rotation.from_rotvec(e.DT*(frozen+alpha[:,None]*(online-frozen)))
    b = Rotation.from_rotvec(e.DT*torch.cat([temporal(v) for v in z[:,:,:12].contiguous().split(512)]).numpy())
    p = e.compact_probability(e.pack_probability(e.model_for(held,'graph_slstm')),
                              e.risk_inputs(t,d['x'][:,:12],a,b,truth))
    pred = q[t]*e.midpoint_correction(a,b,p)
    return dict(graph=e.distance(Rotation.from_rotvec(e.DT*frozen),truth),
                online=e.distance(Rotation.from_rotvec(e.DT*online),truth),
                dual=e.distance(a,truth),scalar=e.distance(b,truth),
                equal=e.distance(e.midpoint_correction(a,b,np.full(len(t),.5)),truth),
                gap=e.distance(a,b),pred=pred.as_quat(),alpha=alpha,p=p,error=e.distance(pred,q[t+5]),
                hold=e.distance(q[t],q[t+5]),
                gyro=e.distance(q[t]*Rotation.from_rotvec(.05*x[:,-1,:3]),q[t+5]))


class Recorder:
    """Consume only newly delivered synchronized batches, independent of GUI rate."""
    def __init__(self, source):
        self.source = source
        self.batches = []
        self.count = 0
        self.next_ns = None

    def push(self, batch):
        grid = batch['grid']
        if not len(grid):
            return
        if ((self.next_ns is not None and grid[0] != self.next_ns)
                or np.any(np.diff(grid) != 10_000_000)
                or any(len(batch[k]) != len(grid) for k in FIELDS)):
            raise ValueError('采集时间不连续或通道长度不一致')
        self.batches.append({k:batch[k].copy() for k in FIELDS})
        self.count += len(grid)
        self.next_ns = grid[-1]+10_000_000

    def save(self, events, folder=None):
        data = dict(source=self.source)
        for k in FIELDS:
            data[k] = np.concatenate([b[k] for b in self.batches])
        return capture(data,0,self.count-1,events,folder or CAPTURES)
