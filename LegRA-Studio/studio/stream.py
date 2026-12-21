"""Causal counterpart of engine.infer. One update per contiguous 10 ms tick."""
from collections import deque
import time
import numpy as np
from scipy.spatial.transform import Rotation as R
import engine as core
from engine import e,torch,SEED


class Stream:
    def __init__(self,held='upstairs1'):
        torch.set_num_threads(1)
        enc,scale,self.cfg=core.setup()
        self.encode,self.scale=enc[SEED],scale[SEED]
        with np.load(e.FOLDS/held/'scale.npz') as f:
            self.mu,self.sd=f['mean'],f['scale']
        self.graph=e.CrossLeg(e.GraphBase(self.mu,self.sd))
        self.temporal=e.ScalarLSTM()
        for k,m in [('slstm',self.temporal),('graph',self.graph)]:
            state=torch.load(e.OUT/k/f'{held}_{SEED}.pt',map_location='cpu',weights_only=True)
            m.load_state_dict(state['weights'])
            m.eval()
        self.diff=state['diff_rms']
        fold=e.settings().set_index('held').loc[held]
        self.base,self.width=float(fold.base),int(fold.ticks)
        self.pack=e.pack_probability(e.model_for(held,'graph_slstm'))
        self.reset()

    def reset(self):
        self.frames=deque(maxlen=125)
        self.pairs=deque(maxlen=106)
        self.errors=deque(maxlen=10)
        self.mix=deque(maxlen=self.width)
        n=len(self.scale)+1
        self.head=np.zeros((n,3))
        self.inv=np.eye(n)/self.cfg['penalty']
        self.seq=0

    @torch.inference_mode()
    def push(self,x,q):
        start=time.perf_counter()
        self.frames.append(x)
        if len(self.frames)<20:
            return
        frames=np.asarray(self.frames)
        batch=frames[None,-20:]
        c=self.cfg
        z=e.standardize(batch,c['mu'],c['sd']).numpy()
        hidden,prior=self.encode(dict(z=z,current=batch[:,-1,:3]))
        h=core.normalize(hidden,self.scale)[0]
        online=prior[0]+h@self.head
        inputs=e.standardize(batch,self.mu,self.sd)
        frozen=self.graph(*self.graph.prepare(inputs,self.diff)).numpy()[0]
        delta=online-frozen
        alpha=self.base
        if self.mix:
            cross,energy=np.sum(self.mix,axis=0)
            if energy>1e-12:
                alpha=np.clip(cross/energy,0,1)
        a=R.from_rotvec(.05*(frozen+alpha*delta))
        b=R.from_rotvec(.05*self.temporal(inputs[:,:,:12].contiguous()).numpy()[0])
        rotation=R.from_quat(q)
        current=dict(a=a.as_quat(),b=b.as_quat(),truth=[0.,0.,0.,1.],rotation=rotation,
                     z=z[0,-1].astype(float),h=h,prior=prior[0],delta=delta,frozen=frozen)
        self.pairs.append(current)
        # Dummy targets are never features: delayed_mean excludes all six pending entries.
        ticks=np.arange(len(frames)-len(self.pairs),len(frames))
        args=[R.from_quat([r[k] for r in self.pairs]) for k in ('a','b','truth')]
        risk=e.risk_inputs(ticks,frames[:,:12],*args)
        p=e.compact_probability(self.pack,risk)[-1]
        pred=rotation*b*R.from_rotvec(p*(b.inv()*a).as_rotvec())
        current['pred']=pred
        self.seq+=1
        out=dict(pred=pred.as_quat(),alpha=float(alpha),p=float(p),gap=risk.angle[-1],
                 seq=self.seq,ref=rotation.as_quat())
        if len(self.pairs)>5:
            old=self.pairs[-6]
            truth=old['rotation'].inv()*rotation
            old['truth']=truth.as_quat()
            y=truth.as_rotvec()/.05
            out['error']=np.rad2deg((old['pred'].inv()*rotation).magnitude())
            out['matched']=old['pred'].as_quat()
            d=old['delta']
            self.mix.append((d@(y-old['frozen']),d@d))
            residual=y-old['prior']
            self.errors.append(residual)
            consistency=np.linalg.norm(np.sum(self.errors,axis=0))/max(1e-12,np.linalg.norm(self.errors,axis=1).sum())
            change=current['z']-old['z']
            rms=np.array([np.mean(v*v) for v in (change[:3],change[3:6],change[6:12])])
            sim=1/(1+np.mean(rms/c['scales']**2))
            gate=c['floor']+(1-c['floor'])*min(1,consistency)*sim
            v=self.inv@old['h']
            gain=v*(gate/(1+gate*(old['h']@v)))
            self.head+=np.outer(gain,residual-old['h']@self.head)
            self.inv-=np.outer(gain,v)
        out['ms']=(time.perf_counter()-start)*1000
        return out

