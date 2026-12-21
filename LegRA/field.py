"""TRON1 read-only acquisition. SDK runs in its own process on Windows."""
import datetime, sys, subprocess
from dashboard import Dashboard
import ipaddress
import json
import multiprocessing as mp
import os
from pathlib import Path
import queue
import time
import tkinter as tk
from tkinter import ttk, filedialog, messagebox

HERE = Path(__file__).resolve().parent
KEYS = {'imu': ('gyro','acc','quat'), 'motor': ('q','dq','tau','motor_names'),
        'joy': ('axes','buttons')}
MARKS = ['开始运动','进入楼梯','离开楼梯','开始转向','进入静止','异常事件']


STUDIO=HERE.parent/'LegRA-Studio'/'studio'
sys.path.insert(0,str(STUDIO))
from quality import Quality, Grid, Calibration, order_for


def inference(order,inputs,outputs,ready):
    os.environ['OPENBLAS_NUM_THREADS']='1'
    sys.path.insert(0,str(STUDIO))
    from compute_live import compute
    compute(order,inputs,outputs,ready)


def live_view(source,order,outputs,replay):
    os.environ['OPENBLAS_NUM_THREADS']='1'
    sys.path.insert(0,str(STUDIO))
    from live import run
    run(source,order,outputs,replay)


def packet(kind, msg):
    return dict(rx_ns=time.time_ns(),mono_ns=time.perf_counter_ns(),kind=kind,
                stamp=int(msg.stamp), **{k:list(getattr(msg,k)) for k in KEYS[kind]})


def subscribe(robot, ip, send):
    if not robot.init(ip):
        raise RuntimeError('SDK 初始化失败，请核对机器人 Wi-Fi 和 IP')
    for kind, method in [('imu',robot.subscribeImuData),('motor',robot.subscribeRobotState),
                         ('joy',robot.subscribeSensorJoy)]:
        def callback(msg, key=kind):
            try:
                send(packet(key,msg))
            except Exception as exc:
                send(dict(kind='error',message=str(exc)))
        if method(callback) is False:
            send(dict(kind='warning' if kind=='joy' else 'error',message=kind+' 订阅失败'))


def make_robot(model):
    if model=='TRON1':
        os.environ['ROBOT_TYPE']='WF_TRON1A'
    elif model=='TRON2':
        os.environ.pop('ROBOT_TYPE',None)
    else:
        raise ValueError(model)
    from limxsdk.robot import Robot, RobotType
    return Robot(RobotType.Tron2 if model=='TRON2' else RobotType.PointFoot)


def worker(ip, path, channel, stop, dropped, model):
    def send(obj):
        if stop.is_set():
            return
        try:
            channel.put_nowait(obj)
        except queue.Full:
            with dropped.get_lock():
                dropped.value += 1
    try:
        if path:
            with open(path,encoding='utf8') as src:
                epoch = time.perf_counter_ns()
                first = None
                for line in src:
                    obj = json.loads(line)
                    if obj['kind'] not in (*KEYS,'event'):
                        continue
                    if first is None:
                        first = obj['mono_ns']
                    delay = obj['mono_ns']-first+epoch-time.perf_counter_ns()
                    if stop.wait(max(0,delay/1e9)):
                        return
                    send(obj)
            channel.put(dict(kind='end'))
            return
        robot=make_robot(model)
        # SDK 4.1.0 may crash in its native destructor before init succeeds.
        # The dedicated Windows worker owns the SDK. Flush errors before exit.
        try:
            subscribe(robot,ip,send)
            stop.wait()
        except Exception as exc:
            channel.put(dict(kind='error',message=str(exc)))
            channel.close()
            channel.join_thread()
        os._exit(0)
    except Exception as exc:
        channel.put(dict(kind='error',message=str(exc)))


class Session:
    def __init__(self, folder, source, scene, model='TRON1',order='wxyz',calibration=None):
        folder.mkdir(parents=True,exist_ok=True)
        self.path = folder/(model+'_'+datetime.datetime.now().strftime('%Y%m%d_%H%M%S_%f')+'.jsonl')
        self.file = self.path.open('x',encoding='utf8')
        self.count = dict.fromkeys(KEYS,0)
        self.quality=Quality(model,order)
        self.write(dict(kind='header',version=2,calibration=calibration,source=source,scene=scene,
                        model=model,quat_order=order,robot='WF_TRON1A' if model=='TRON1' else model,created_ns=time.time_ns()))

    def write(self,obj):
        self.file.write(json.dumps(obj,ensure_ascii=False,separators=(',',':'))+'\n')
        if obj['kind'] in KEYS:
            self.count[obj['kind']] += 1
            self.quality.add(obj)

    def finish(self,drops):
        try:
            self.write(dict(kind='summary',counts=self.count,queue_drops=drops))
        finally:
            self.file.close()
        try:
            return self.quality.report(self.path,drops)
        except OSError as exc:
            return '报告写入失败 '+str(exc)


class App(Dashboard):
    def __init__(self,root):
        self.root=root
        self.process=self.session=None
        self.folder=HERE/'records'
        self.ip=tk.StringVar(value='10.192.1.2')
        self.scene=tk.StringVar(value='平地')
        self.status=tk.StringVar(value='请先连接机器人 Wi-Fi，或选择本地演示')
        self.notice=tk.StringVar(value=str(self.folder))
        self.latest={}
        self.demo_path=HERE/'demo.jsonl'
        self.marks=MARKS
        self.source=''
        self.live_process=None
        self.order=tk.StringVar(value='wxyz')
        self.monitor=None
        self.cal=None
        self.calibration=None
        self.report_path=None
        self.build()
        with self.demo_path.open(encoding='utf8') as src:
            for line in src:
                obj=json.loads(line)
                if obj.get('mono_ns',0)>12_000_000_000:
                    break
                if obj['kind'] in KEYS:
                    self.latest[obj['kind']]=obj
                    self.ingest(obj)
        self.status.set('静态预览  ·  TRON1 上楼样本     /     点击「本地演示」播放，或连接机器人开始接收数据')
        root.protocol('WM_DELETE_WINDOW',self.close)
        root.after(40,self.poll)

    def studio(self):
        subprocess.Popen([str(HERE/'runtime'/'pythonw.exe'),'-E','-s','-X','utf8',str(STUDIO/'app.py')],cwd=STUDIO)

    def forecast(self):
        if self.live_process and self.live_process.is_alive():
            self.end_forecast()
            return
        if not self.process:
            if not messagebox.askyesno('实时预测','尚未连接。播放 TRON1 演示并运行 E10 预测？'):
                return
            self.start(self.demo_path)
        if self.active_model!='TRON1':
            self.notice.set('E10 只适配 TRON1，当前机型仍可采集原始数据')
            return
        if not self.replay and not messagebox.askokcancel('确认输入映射',
            '请核对 TRON1 左右腿顺序为 0/1/2 与 4/5/6，角速度 rad/s，关节角 rad，'
            '加速度 m/s²，四元数 '+self.order.get()+'。采样使用本机接收时钟。'):
            return
        self.pipe=mp.Queue(500)
        self.model_ready=mp.Event()
        self.pipe.cancel_join_thread()
        self.results=mp.Queue()
        self.compute_job=mp.Process(target=inference,args=(self.order.get(),self.pipe,self.results,self.model_ready),daemon=True)
        self.compute_job.start()
        self.live_process=mp.Process(target=live_view,args=(self.source,self.order.get(),self.results,self.replay),daemon=True)
        self.live_process.start()
        self.overflow=False
        self.predict_button.config(text='加载模型…')
        self.notice.set('正在启动独立预测窗口，原始采集不受影响')

    def end_forecast(self):
        if self.live_process:
            try:
                self.pipe.put_nowait(None)
            except queue.Full:
                self.compute_job.terminate()
            if not self.live_process.is_alive() and self.compute_job.is_alive():
                self.compute_job.terminate()
            self.pipe.close()
            self.results.close()
            self.live_process=None
        self.predict_button.config(text='实时预测')

    def calibrate(self):
        if not self.process or not self.ready():
            self.notice.set('请先连接机器人或回放静止记录，等待双流正常')
            return
        self.calibration=None
        self.cal=Calibration()
        self.notice.set('请保持机器人静止 5 秒，自动计算零偏与噪声')

    def observe(self,obj):
        for _ in self.monitor.feed(obj):
            pass
        if self.cal is not None:
            result=self.cal.add(obj)
            if result is not None:
                self.cal=None
                if result['ok']:
                    self.calibration=result
                    self.notice.set(f"标定完成  ·  零偏 {result['gyro_bias']} rad/s  ·  重力差 {result['gravity_offset']:+.3f} m/s²")
                    try:
                        self.folder.mkdir(exist_ok=True,parents=True)
                        name=self.active_model+datetime.datetime.now().strftime('_%Y%m%d_%H%M%S_%f.calibration.json')
                        (self.folder/name).write_text(json.dumps(dict(model=self.active_model,source=self.source,
                            order=self.order.get(),**result),indent=2,ensure_ascii=False),encoding='utf8')
                    except OSError as exc:
                        self.notice.set('标定文件写入失败 '+str(exc))
                else:
                    self.notice.set(result['reason'])

    def show_report(self):
        if self.report_path and self.report_path.exists():
            os.startfile(str(self.report_path))
        else:
            self.notice.set('保存采集后，质量报告与记录保存在同一目录')

    def directory(self):
        if not self.session:
            path=filedialog.askdirectory()
            if path:
                self.folder=Path(path)
                self.notice.set(path)

    def choose(self):
        if self.session:
            return
        path=filedialog.askopenfilename(filetypes=[('LegRA','*.jsonl')])
        if path:
            self.start(Path(path))

    def start(self,path):
        if self.session:
            self.notice.set('请先保存当前采集')
            return
        ip=self.ip.get().strip()
        if not path:
            try:
                ipaddress.IPv4Address(ip)
            except ValueError:
                self.status.set('请输入有效 IPv4 地址')
                return
        model=self.model.get()
        order=self.order.get()
        if path:
            try:
                with path.open(encoding='utf8') as f:
                    header=json.loads(f.readline())
            except (OSError,ValueError) as exc:
                self.status.set('无法读取记录  '+str(exc))
                return
            order='xyzw' if path==self.demo_path else order
            model='TRON1' if path==self.demo_path else 'UNKNOWN'
            if header.get('kind')=='header':
                order=order_for(header,order)
                model=header.get('model',header.get('robot'))
                if model=='WF_TRON1A':
                    model='TRON1'
                if model not in ('TRON1','TRON2'):
                    model='UNKNOWN'
        self.disconnect()
        self.previous_order=self.order.get()
        self.order.set(order)
        self.monitor=Grid(model)
        self.calibration=None
        self.active_model=model
        self.connection_model=self.model.get()
        if path and model in ('TRON1','TRON2'):
            self.model.set(model)
            self.select_model()
        self.end=0
        for scope in self.scopes:
            scope.data.clear()
            scope.reset()
        self.source='回放 '+path.name if path else 'Wi-Fi '+ip
        self.replay=bool(path)
        self.latest={}
        self.seen={}
        self.rates=dict.fromkeys(KEYS,0)
        self.hz=self.rates.copy()
        self.epoch=self.flush=time.monotonic()
        self.warning=''
        self.channel=mp.Queue(10000)
        self.stop=mp.Event()
        self.drops=mp.Value('i',0)
        self.process=mp.Process(target=worker,args=(ip,path,self.channel,self.stop,self.drops,model),daemon=True)
        self.process.start()
        self.status.set('等待数据流…')
        self.notice.set(str(self.folder))
        self.controls()
        self.badge.config(text=model+('   /   回放' if path else '   /   实机'))

    def record(self):
        if self.session or not self.process or not self.ready():
            return
        try:
            self.session=Session(self.folder,self.source,self.scene.get(),self.active_model,self.order.get(),self.calibration)
            self.started=time.monotonic()
            self.controls()
            self.start_drops=self.drops.value
            self.rec.config(state='disabled')
            self.notice.set('录制中  '+self.session.path.name)
        except OSError as exc:
            self.notice.set(str(exc))

    def mark(self,name):
        if self.session:
            try:
                self.session.write(dict(kind='event',label=name,rx_ns=time.time_ns(),
                                        mono_ns=self.last if self.replay else time.perf_counter_ns()))
                self.notice.set('录制中  ·  已标记 '+name)
            except OSError as exc:
                self.io_error(exc)

    def io_error(self,exc):
        f=self.session.file
        self.session=None
        self.controls()
        try:
            f.close()
        except OSError:
            pass
        self.notice.set('写入失败，请检查磁盘  '+str(exc))

    def save(self):
        if self.session:
            try:
                s=self.session
                state=s.finish(self.drops.value-self.start_drops)
                self.session=None
                self.controls()
                self.report_path=s.path.with_suffix('.quality.txt')
                self.notice.set(f'已保存  {s.path.name}   ·   {state}   ·   点击「质量报告」查看')
            except OSError as exc:
                self.io_error(exc)

    def disconnect(self):
        self.end_forecast()
        self.save()
        if self.process:
            self.stop.set()
            self.process.join(.35)
            if self.process.is_alive():
                self.process.terminate()
                self.process.join(.5)
            self.channel.close()
            self.process=None
            self.monitor.finish()
            self.model.set(self.connection_model)
            self.order.set(self.previous_order)
            self.cal=None
        self.rec.config(state='disabled')
        self.controls()
        self.select_model()
        self.status.set('未连接')
        if self.latest and hasattr(self,'active_model'):
            self.status.set('已断开  ·  保留 '+self.active_model+' 最后一帧')

    def close(self):
        self.disconnect()
        self.root.destroy()

    def ready(self):
        return all(time.monotonic()-self.seen.get(k,-10)<1 for k in ('imu','motor'))

    def poll(self):
        self.root.after(6,self.poll)
        if not self.process:
            return
        now=time.monotonic()
        for _ in range(2000):
            try:
                obj=self.channel.get_nowait()
            except queue.Empty:
                if not self.process.is_alive():
                    self.disconnect()
                    self.status.set('采集进程已退出，请检查 SDK 和网络')
                break
            kind=obj['kind']
            if kind in ('error','end'):
                self.disconnect()
                self.status.set(obj.get('message','回放结束'))
                return
            if kind=='warning':
                self.warning=obj['message']
                continue
            if kind=='event':
                self.notice.set('回放标记  '+obj['label'])
            else:
                if self.live_process and self.model_ready.is_set() and kind in ('imu','motor'):
                    try:
                        if self.overflow:
                            self.pipe.put_nowait('reset')
                            self.overflow=False
                        self.pipe.put_nowait(obj)
                    except queue.Full:
                        self.overflow=True
                self.observe(obj)
                self.ingest(obj)
                self.latest[kind]=obj
                self.last=obj['mono_ns']
                self.seen[kind]=now
                self.rates[kind]+=1
            if self.session:
                try:
                    self.session.write(obj)
                except OSError as exc:
                    self.io_error(exc)
        if not self.process:
            return
        if now-self.epoch>=1:
            self.hz={k:round(v/(now-self.epoch)) for k,v in self.rates.items()}
            self.epoch=now
            self.rates=dict.fromkeys(KEYS,0)
            if self.session:
                try:
                    self.session.file.flush()
                except OSError as exc:
                    self.io_error(exc)
        ok=self.ready()
        self.rec.config(state='normal' if ok and not self.session else 'disabled')
        state='双流正常' if ok else '等待或中断 · 请核对 IP 与数据流'
        if self.session:
            state+=f'   ● 录制中  {sum(self.session.count.values())} 条'
        self.status.set(f"{self.source}   |   {state}   |   遥控器 {self.hz['joy']} Hz   {self.warning}")


if __name__=='__main__':
    mp.freeze_support()
    window=tk.Tk()
    App(window)
    window.mainloop()
