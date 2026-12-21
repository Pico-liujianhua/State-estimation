"""Receipt-clock quality, shared by acquisition, replay and inference."""
import math
from collections import Counter
from statistics import fmean, pstdev

STEP=10_000_000
LIMIT=25_000_000

def order_for(header, fallback='wxyz'):
    # Legacy Field wrote the UI default even for direct SDK captures.
    if (header.get('version')==1 and header.get('model','TRON1')=='TRON1'
            and header.get('source','').startswith('Wi-Fi ')):
        return 'wxyz'
    return header.get('quat_order',fallback)


class Grid:
    def __init__(self,model='TRON1',limit=LIMIT):
        self.model=model
        self.limit=limit
        self.last={}
        self.previous=-1
        self.t=None
        self.total=self.valid=self.held=self.gaps=self.late=0
        self.run=self.best=self.windows=self.scored=0
        self.strict_run=self.strict_best=self.strict_windows=0
        self.last_dt={}
        self.max_dt=Counter()
        self.zero=Counter()
        self.count=Counter()
        self.imu_held=self.motor_held=0

    def feed(self,obj):
        k=obj['kind']
        if k not in ('imu','motor'):
            return
        s=int(obj['mono_ns'])
        self.count[k]+=1
        if obj.get('stamp')==0:
            self.zero[k]+=1
        if s<self.previous:
            self.late+=1
            return
        self.previous=s
        if self.t is None:
            self.t=s
        if k in self.last:
            dt=(s-self.last[k]['mono_ns'])/1e6
            self.last_dt[k]=dt
            self.max_dt[k]=max(self.max_dt[k],dt)
        while self.t<s:
            yield self.sample()
            self.t+=STEP
            if s-self.t>100*STEP and self.t>max(v['mono_ns'] for v in self.last.values())+self.limit:
                skipped=(s-self.t)//STEP
                self.total+=skipped
                self.t+=skipped*STEP
        self.last[k]=obj

    def finish(self):
        if self.t is not None and self.t==self.previous:
            row=self.sample()
            self.t+=STEP
            return row

    def sample(self):
        self.total+=1
        a,b=self.last.get('imu'),self.last.get('motor')
        ok=a is not None and b is not None
        if ok:
            da,db=self.t-a['mono_ns'],self.t-b['mono_ns']
            ok=(max(da,db)<=self.limit and len(a['gyro'])==len(a['acc'])==3
                and len(a['quat'])==4 and .9<math.hypot(*a['quat'])<1.1
                and len(b['q'])>0 and all(map(math.isfinite,(*a['gyro'],*a['acc'],*b['q'],*b['dq']))))
            if self.model=='TRON1':
                ok=ok and (len(b['q'])==8 or (len(b['q'])==6 and b.get('q_indices')==[0,1,2,4,5,6]))
        if not ok:
            self.gaps+=int(self.run>0)
            self.strict_run=self.run=0
            return
        self.valid+=1
        self.run+=1
        self.best=max(self.best,self.run)
        self.windows+=self.run>=20
        self.scored+=self.run>=25
        if max(da,db)>STEP:
            self.held+=1
            self.imu_held+=da>STEP
            self.motor_held+=db>STEP
            self.strict_run=0
        else:
            self.strict_run+=1
            self.strict_best=max(self.strict_best,self.strict_run)
            self.strict_windows+=self.strict_run>=20
        return self.t,a,b

    def status(self):
        dt=lambda key: self.last_dt.get(key,0)
        return (f"间隔 IMU {dt('imu'):.1f} / 电机 {dt('motor'):.1f} ms    "
                f"有效 {self.valid/max(1,self.total):.1%}    延用 {self.held} 帧    "
                f"20 帧窗口 {self.windows/max(1,self.total-19):.1%}    中断 {self.gaps}")


class Calibration:
    def __init__(self):
        self.start=None
        self.done=False
        self.values={'imu':[],'motor':[]}
        self.result=None

    def add(self,obj):
        k=obj['kind']
        if self.done or k not in self.values:
            return
        t=obj['mono_ns']
        if self.start is None:
            self.start=t
        self.values[k].append(obj)
        if t-self.start>=5_000_000_000:
            self.done=True
            self.result=self.calculate()
            self.values.clear()
            return self.result

    def calculate(self):
        imu,motor=self.values.values()
        for data in (imu,motor):
            if len(data)<350 or max(y['mono_ns']-x['mono_ns'] for x,y in zip(data,data[1:]))>100_000_000:
                return dict(ok=False,reason='5 秒内有效样本不足或断流')
        if (any(len(v['gyro'])!=3 or len(v['acc'])!=3 or not all(map(math.isfinite,v['gyro']+v['acc'])) for v in imu)
                or any(not v['q'] or len(v['q'])!=len(motor[0]['q']) or not all(map(math.isfinite,v['q'])) for v in motor)):
            return dict(ok=False,reason='通道缺失或非有限值')
        def stats(key):
            cols=list(zip(*(v[key] for v in imu)))
            return [round(fmean(x),7) for x in cols],[round(pstdev(x),7) for x in cols]
        g,gs=stats('gyro')
        a,ast=stats('acc')
        span=max(max(x)-min(x) for x in zip(*(v['q'] for v in motor)))
        offset=math.hypot(*a)-9.80665
        if not (max(gs)<.01 and max(ast)<.12 and math.hypot(*g)<.08 and span<.02 and abs(offset)<1):
            return dict(ok=False,reason='检测到运动或异常，请保持静止后重试')
        return dict(ok=True,gyro_bias=g,gyro_std=gs,acc_mean=a,acc_std=ast,
                    gravity_offset=round(offset,6),joint_span=round(span,6),imu_samples=len(imu))


class Quality:
    def __init__(self,model,order):
        self.grid=Grid(model)
        self.order=order
        self.cal=Calibration()

    def add(self,obj):
        for _ in self.grid.feed(obj):
            pass
        self.cal.add(obj)

    def report(self,path,drops):
        g=self.grid
        g.finish()
        ratio=g.windows/max(1,g.total-19)
        state='连续数据不足' if g.best<31 else ('建议复核' if drops or g.late or ratio<.95 or g.held else '连续性通过')
        cal=self.cal.result
        rows=[f'采集质量报告    {path.name}',f'{g.model}   四元数 {self.order}    {state}',
              '本机单调时钟 · 100 Hz · 仅使用网格时刻已到达的样本',
              f'网格 {g.total}   有效 {g.valid} ({g.valid/max(1,g.total):.2%})   无效 {g.total-g.valid}',
              f'双流年龄均 ≤10 ms  {g.valid-g.held}   超过 10 至 25 ms 沿用 {g.held}（IMU {g.imu_held}，电机 {g.motor_held}，可重叠）',
              f'最长连续段 {g.best} 帧   中断 {g.gaps} 次   严格 10 ms 下最长 {g.strict_best} 帧',
              f'20 帧完整窗口 {g.windows}/{max(0,g.total-19)} ({ratio:.2%})   严格窗口 {g.strict_windows}   含 5 帧后参考的连续窗口 {g.scored}',
              f'队列丢弃 {drops}   逆序排除 {g.late}   队列计数不代表无线网络丢包率']
        for k in ('imu','motor'):
            rows.append(f'{k}   {g.count[k]} 条   最大接收间隔 {g.max_dt[k]:.2f} ms   SDK 时间戳为零 {g.zero[k]} 条')
        rows+=['','开头 5 秒静止检查（仅估计，不自动修改原始数据或模型输入）']
        if cal and cal['ok']:
            rows+=[f"角速度零偏 {cal['gyro_bias']} rad/s    标准差 {cal['gyro_std']}",
                   f"加速度均值 {cal['acc_mean']} m/s²    标准差 {cal['acc_std']}",
                   f"合加速度相对 9.80665 的差 {cal['gravity_offset']:+.4f} m/s²    最大关节跨度 {cal['joint_span']} rad"]
        else:
            rows.append(cal['reason'] if cal else '时长不足 5 秒')
        rows+=['','本报告仅评价采集连续性。沿用帧不是新测量，不能据此确认时钟同步或预测精度。']
        path.with_suffix('.quality.txt').write_text('\n'.join(rows),encoding='utf-8-sig')
        return state

