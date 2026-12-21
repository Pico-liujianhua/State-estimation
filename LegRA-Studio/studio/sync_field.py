import json
from pathlib import Path
import numpy as np

from quality import Grid,order_for
DEMO=Path(__file__).resolve().parents[2]/'LegRA'/'demo.jsonl'


class Align(Grid):
    def __init__(self,order='wxyz'):
        super().__init__()
        self.order=order

    def sample(self):
        row=super().sample()
        if row is None:
            return
        _,a,b=row
        angles=b['q']
        if len(angles)==8:
            angles=[angles[j] for j in (0,1,2,4,5,6)]
        elif len(angles)!=6 or b.get('q_indices')!=[0,1,2,4,5,6]:
            raise ValueError('TRON1 关节顺序不匹配，已停止预测')
        speeds=b['dq']
        if len(speeds)==8:
            speeds=[speeds[3],speeds[7]]
        elif len(speeds)!=2:
            speeds=[0.,0.] # unused IJ channels
        q=np.asarray(a['quat'],float)
        if self.order=='wxyz':
            q=np.roll(q,-1)
        x=np.array([*a['gyro'],*a['acc'],*angles,*speeds],dtype=np.float32)
        if x.shape!=(14,) or not np.isfinite(x).all() or q.shape!=(4,) or not .9<np.linalg.norm(q)<1.1:
            return None
        return self.t,a['mono_ns'],b['mono_ns'],x,q


def read_field(path,order):
    sync=Align(order)
    marks=[]
    best=[]
    segment=[]
    total=0
    gaps=0
    def accept(row):
        nonlocal segment,best,total,gaps
        if row is None:
            if segment:
                gaps+=1
            segment=[]
        else:
            total+=1
            segment.append(row)
            if len(segment)>len(best):
                best=segment
    with path.open(encoding='utf-8-sig') as src:
        for index,line in enumerate(src):
            obj=json.loads(line)
            if index==0:
                if obj['kind']=='header':
                    if obj.get('model',obj.get('robot')) not in ('WF_TRON1A','TRON1'):
                        raise ValueError('E10 仅适用于 TRON1。TRON2 请使用采集端查看波形。')
                    sync.order=order_for(obj,order)
                elif path.resolve()!=DEMO.resolve():
                    raise ValueError('缺少 TRON1 记录头')
                else:
                    sync.order='xyzw'
            if obj['kind']=='event':
                marks.append((obj['mono_ns'],obj['label']))
            for row in sync.feed(obj):
                accept(row)
    if sync.t==sync.previous:
        accept(sync.finish())
    if len(best)<31:
        raise ValueError('未找到连续 31 帧有效数据，请检查采样间隔和通道')
    grid,imu,joint,x,q=map(np.asarray,zip(*best))
    return dict(grid=grid,imu_ns=imu,joint_ns=joint,x=x,xyzw=q,source='upstairs1',
                mode=np.full(len(grid),'TRON1'),field=True,
                coverage=f'最长段 {len(grid)}/{total} · 延用 {sync.held} · 中断 {gaps} · {sync.order}',
                events=[(int((t-grid[0])//STEP),m) for t,m in marks if grid[0]<=t<=grid[-1]])

