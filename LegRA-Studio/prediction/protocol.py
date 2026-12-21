"""Causal 100 Hz observations from ROS1 recorder times. One grid per recording."""
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parent
SPLIT={'train':(0,100),'val':(100,135),'test':(135,250)}
NAME='staircase_scene_1'
I=list(range(6)); J=list(range(6,12)); W=[12,13]
GROUPS={'I':I,'J':J,'W':W,'JW':J+W,'IJ':I+J,'IW':I+W,'IJW':I+J+W}
FEATURES='gx gy gz ax ay az q0 q1 q2 q4 q5 q6 dq3 dq7'.split()

def align(time,grid):
    assert np.all(np.diff(time)>=0)
    ix=np.searchsorted(time,grid,side='right')-1
    return ix.clip(min=0),(ix>=0)&(grid-time[ix]<=10_000_000)

def windows(x,ok):
    idx=np.arange(49,len(x)-10)
    lost=np.r_[0,np.cumsum(~ok)]
    idx=idx[(lost[idx+1]==lost[idx-49]) & ok[idx+10]]
    return x[idx[:,None]+np.arange(-49,1)],x[idx+10,:3],idx

def mode_labels(t,events):
    def at(time):
        mode=np.full(len(t),'unknown',dtype='U12')
        for point,label in events:
            mode[time>=point]=label
        return mode
    m=at(t)
    m[m!=at(t+.1)]='switch'
    return m

def scores(e):
    e=np.asarray(e,dtype=float)
    return dict(n=len(e),rmse=np.sqrt(np.mean(e**2)),mae=np.mean(abs(e)),
                p95_abs=np.quantile(abs(e),.95),
                **dict(zip(['rmse_x','rmse_y','rmse_z'],np.sqrt(np.mean(e**2,axis=0)))))

def prepare(name=NAME):
    from rosbags.rosbag1 import Reader
    from rosbags.typesys import Stores,get_typestore
    ts=get_typestore(Stores.ROS1_NOETIC)
    imu=[];joint=[];it=[];jt=[];events=[]
    with Reader(ROOT.parent/'data/legged_wheel/raw'/f'{name}.bag') as b:
        wanted={'/imu_data','/joint_states','/topic/limx/diagnostic'}
        for c,t,raw in b.messages([c for c in b.connections if c.topic in wanted]):
            q=ts.deserialize_ros1(raw,c.msgtype)
            if c.topic=='/imu_data':
                w=q.angular_velocity;a=q.linear_acceleration
                imu.append([w.x,w.y,w.z,a.x,a.y,a.z]);it.append(t)
            elif c.topic=='/joint_states':
                assert q.name==[f'joint_{k}' for k in range(8)]
                joint.append([*q.position[:3],*q.position[4:7],q.velocity[3],q.velocity[7]])
                jt.append(t)
            elif q.name=='controller':
                events.append((t,q.message.split('/')[-1]))
    origin=max(it[0],jt[0])
    grid=np.arange(origin,min(it[-1],jt[-1])+1,10_000_000,dtype=np.int64)
    it=np.array(it);jt=np.array(jt)
    ii,iv=align(it,grid);ji,jv=align(jt,grid)
    x=np.c_[np.array(imu)[ii],np.array(joint)[ji]].astype('f')
    ok=iv&jv&np.isfinite(x).all(1)
    t=(grid-origin)*1e-9
    events=[((a-origin)*1e-9,k) for a,k in events]
    mode=mode_labels(t,events)
    dest=ROOT/'cache';dest.mkdir(exist_ok=True)
    np.savez_compressed(dest/f'{name}.npz',x=x,t=t,ok=ok,mode=mode,grid=grid,
                        imu_ns=it[ii],joint_ns=jt[ji],features=FEATURES)
    print(name,len(t),'invalid',sum(~ok),'IMU changes/s',round(np.any(np.diff(imu,axis=0)!=0,1).sum()/t[-1],1),events,flush=True)

def segments():
    result={}
    with np.load(ROOT/'cache'/f'{NAME}.npz') as d:
        for key,(lo,hi) in SPLIT.items():
            section=(d['t']>=lo)&(d['t']<hi)
            # Reject any held reading from before this split, even at the boundary.
            bound=d['grid'][section][0]
            good=d['ok'] & (d['imu_ns']>=bound) & (d['joint_ns']>=bound)
            x,y,i=windows(d['x'][section],good[section])
            assert np.all(d['imu_ns']<=d['grid']) and np.all(d['joint_ns']<=d['grid'])
            result[key]=(x,y,d['t'][section][i],d['mode'][section][i])
    return result

if __name__=='__main__':
    prepare()
