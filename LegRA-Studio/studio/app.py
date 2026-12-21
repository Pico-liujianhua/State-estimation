"""LegRA offline desktop console."""
import os,sys,subprocess
os.environ['OPENBLAS_NUM_THREADS']='1'
import csv
import time
import traceback
from pathlib import Path

import numpy as np
import pyqtgraph as pg
from PySide6 import QtCore as C, QtGui as G, QtWidgets as W
from scipy.spatial.transform import Rotation
import engine as core
from review import Body,report
from sync_field import read_field

from ui_common import STYLE,TEAL, BLUE, GOLD,NAMES, line, label, button,combo,table

class Loader(C.QThread):
    ready = C.Signal(object)
    failed = C.Signal(str)

    def run(self):
        try:
            if self.path and self.path.suffix.lower()=='.jsonl':
                data=read_field(self.path,self.order)
            else:
                data = core.reopen(self.path) if self.path else core.original(self.name)
            self.ready.emit((data,core.infer(data)))
        except Exception as err:
            traceback.print_exc()
            self.failed.emit(str(err))


class Console(W.QWidget):
    def __init__(self):
        super().__init__()
        self.setWindowTitle('LegRA Studio  /  离线姿态预测')
        self.resize(1300,750)
        self.setStyleSheet(STYLE)
        self.timer = C.QTimer(self,interval=32)
        self.timer.timeout.connect(self.tick)
        self.start = None
        self.data = None
        root = W.QVBoxLayout(self)
        root.setContentsMargins(22,16,22,18)
        root.setSpacing(12)
        head = line(root)
        label(head,'LegRA',TEAL,27)
        label(head,'姿态预测工作台','#e4edf9',19)
        head.addStretch()
        button(head,'实机采集与实时预测',lambda:subprocess.Popen([str(core.ROOT.parent/'LegRA-Field-Fixed.exe')]))
        button(head,'模型评估',lambda:report(self))
        label(head,'●   离线回放      /      100 Hz      /      预测 +50 ms',TEAL)
        bar = line(root,card=True)
        self.source = combo(bar,[f'{n}   ·   {s}' for n,s in zip(NAMES,core.SOURCES)])
        self.source.addItem('外场 JSONL   ·   TRON1')
        self.source.model().item(len(core.SOURCES)).setEnabled(False)
        self.source.activated.connect(lambda _:self.load())
        self.open_btn = button(bar,'打开采集文件',self.open_file)
        self.file = label(bar,'',size=12)
        bar.addStretch()
        button(bar,'导出 CSV',self.export)
        main = line(root)
        root.setStretchFactor(main.parentWidget(),1)
        left = line(main,True,True)
        left.parentWidget().setFixedWidth(289)
        label(left,'3D 姿态示意   /   拖动旋转','#dfebfd',16)
        self.horizon = Body()
        self.horizon.setMinimumHeight(138)
        self.horizon.setStyleSheet('background:transparent')
        left.addWidget(self.horizon,1)
        self.angles = label(left,'',size=15)
        self.angles.setMinimumHeight(113)
        label(left,'累计测地角 RMSE    /    °','#dfebfd',16)
        self.score = label(left,'',size=15)
        self.score.setMinimumHeight(88)
        self.meta = label(left,'',size=13)
        right = line(main,True,True)
        nav = line(right)
        self.tabs = W.QButtonGroup(self)
        for i,title in enumerate(['姿态预测','惯性与关节','融合权重']):
            b = button(nav,title,self.plot)
            b.setCheckable(True)
            self.tabs.addButton(b,i)
            b.setChecked(i==0)
        nav.addStretch()
        self.legend = label(nav,'',size=13)
        self.plots = []
        for _ in range(4):
            view = pg.PlotWidget(background='#111e30')
            view.setMenuEnabled(False)
            view.setMouseEnabled(False,False)
            view.hideButtons()
            view.showGrid(x=True,y=True,alpha=.16)
            view.getAxis('left').setWidth(69)
            right.addWidget(view,1)
            self.plots.append(view)
        self.plots[-1].setLabel('bottom','记录时间 / s')
        player = line(root)
        self.play = button(player,'播放',self.toggle)
        self.play.setObjectName('play')
        button(player,'回到起点',self.reset)
        self.slider = W.QSlider(C.Qt.Horizontal)
        self.slider.valueChanged.connect(self.render)
        self.slider.sliderPressed.connect(self.pause)
        player.addWidget(self.slider,1)
        self.clock = label(player,'','#dfebfd')
        self.speed = combo(player,['0.25×','0.5×','1×','2×','4×'])
        self.speed.setCurrentIndex(2)
        self.speed.currentIndexChanged.connect(self.anchor)
        self.back = player.itemAt(1).widget()
        capture = line(root,card=True)
        self.record = button(capture,'●  开始采集',self.record_click)
        self.record.setObjectName('record')
        self.tag = combo(capture,['上楼','下楼','平地','转向','启停','模式切换'])
        self.mark = button(capture,'添加标记',self.add_event)
        self.mark.setEnabled(False)
        self.log = label(capture,'模拟采集 · 按原始时间戳保存同步数据',size=13)
        capture.addStretch()
        self.info = label(capture,'',GOLD,13)
        self.load()

    def load(self,path=None):
        self.pause()
        self.setEnabled(False)
        self.file.setText('正在计算 LegRA 预测…')
        if hasattr(self,'job'):
            self.job.wait()
            self.job.deleteLater()
        self.job = Loader(self)
        self.job.path = path
        self.job.order=getattr(self,'order','wxyz')
        self.job.name = core.SOURCES[self.source.currentIndex()] if self.source.currentIndex()<len(core.SOURCES) else 'upstairs1'
        self.job.ready.connect(self.loaded)
        self.job.failed.connect(self.failed)
        self.job.start()

    def failed(self,message):
        self.setEnabled(True)
        self.file.setText('加载失败')
        if self.data:
            self.source.setCurrentIndex(len(core.SOURCES) if self.data.get('field') else core.SOURCES.index(self.data['source']))
        W.QMessageBox.warning(self,'无法加载',message)

    def loaded(self,payload):
        self.data,r = payload
        self.loaded_path=self.job.path
        self.source.setCurrentIndex(len(core.SOURCES) if self.data.get('field') else core.SOURCES.index(self.data['source']))
        self.file.setText('采集片段 · '+self.job.path.stem[-21:] if self.job.path else '同步记录 · E10 / seed 11')
        if self.data.get('field'):
            self.file.setText(self.data['coverage']+' · upstairs1 / 11')
        n = len(self.data['grid'])
        self.t = np.arange(n)/100
        self.events = self.data['events'].copy()
        self.ref = Rotation.from_quat(self.data['xyzw']).as_euler('xyz',degrees=True)
        self.pred = np.full_like(self.ref,np.nan)
        self.qpred = np.full((n,4),np.nan)
        self.stats = {k:np.full(n,np.nan) for k in ['error','hold','gyro','alpha','p','graph','online','dual','scalar','equal','gap']}
        if r:
            self.qpred[24:] = r['pred']
            self.pred[24:] = Rotation.from_quat(r['pred']).as_euler('xyz',degrees=True)
            for k,v in self.stats.items():
                v[24:] = r[k]
        self.rmse = {k:np.sqrt(np.nancumsum(v*v)/np.maximum(1,np.arange(n)-23))
                     for k,v in self.stats.items() if k in ('hold','gyro','error')}
        self.log.setText('回放截取 · 保存同步数据与事件' if r else '不足 31 帧，仅回放传感器')
        if self.data.get('field'):
            self.log.setText('外场记录  ·  '+self.job.path.name[-40:])
        self.slider.blockSignals(True)
        self.slider.setRange(0,n-1)
        self.slider.setValue(min(7600,n-1) if not self.job.path else 0)
        self.slider.blockSignals(False)
        self.setEnabled(True)
        self.plot()
        self.file.setToolTip(str(self.job.path or self.job.name))

    def plot(self):
        if not self.data:
            return
        x = self.data['x'].T
        s = self.stats
        page = self.tabs.checkedId()
        if page==0:
            self.legend.setText('蓝  机载参考   /   绿  LegRA   ·   同一目标时刻')
            # Unwrap across ±180° and map prediction to nearest reference turn.
            ref = np.unwrap(self.ref,period=360,axis=0)
            pred = ref+(self.pred-self.ref+180)%360-180
            series = [(k+' °',[a,b]) for k,a,b in zip(['横滚','俯仰','偏航'],ref.T,pred.T)]
            series.append(('误差 °',[s['error']]))
        elif page==1:
            self.legend.setText('蓝 / 绿 / 橙    XYZ 或每腿三个关节')
            series = list(zip(['ω rad/s','a m/s²','左腿 rad','右腿 rad'],x[:12].reshape(4,3,-1)))
        else:
            series = [('α',[s['alpha']]),('p',[s['p']]),('误差 °',[s['error']]),
                      ('RMSE °',[self.rmse['hold'],self.rmse['error'],self.rmse['gyro']])]
            self.legend.setText('α GRU 占比 · p 主干优势概率  |  蓝 保持 / 绿 LegRA / 橙 积分')
        self.lines = []
        for view,(title,values) in zip(self.plots,series):
            view.clear()
            view.setLabel('left',title)
            self.lines.append([(view.plot(pen=pg.mkPen(c,width=1.6)),v)
                               for c,v in zip([BLUE,TEAL,GOLD] if len(values)>1 else [TEAL],values)])
        self.render()

    def render(self):
        i = self.slider.value()
        self.clock.setText(f'{self.t[i]:06.2f} / {self.t[-1]:06.2f} s')
        a,b = self.ref[i],self.pred[i]
        self.horizon.angles = (a,self.pred[i+5] if i+5<len(self.t) else np.full(3,np.nan))
        self.horizon.update()
        valid = np.isfinite(b[0])
        rows = [('同刻','机载参考','预测值')]+[(k,f'{v:.2f}°',f'{w:.2f}°' if valid else '—')
                 for k,v,w in zip(['横滚','俯仰','偏航'],a,b)]
        self.angles.setText(table(rows))
        self.score.setText(table([(k,f'{self.rmse[key][i]:.4f}' if valid else '—','')
                          for k,key in [('姿态保持','hold'),('角速度积分','gyro'),('LegRA','error')]]))
        self.meta.setText(f'有效预测   {i-23 if valid else 0} 帧   ·   {self.data["mode"][i]}\n3D   蓝 当前  /  绿 +50 ms')
        j = max(0,i-800)
        for view,lines in zip(self.plots,self.lines):
            for curve,values in lines:
                curve.setData(self.t[j:i+1],values[j:i+1])
            end = max(8,self.t[i])
            view.setXRange(end-8,end,padding=0)
        last = next((s for k,s in reversed(self.events) if k<=i),'—')
        self.info.setText(f'最近标记  {last}')
        if self.start is not None:
            first = self.start+self.recorder.count
            self.recorder.push({k:self.data[k][first:i+1] for k in core.FIELDS})
            self.log.setText(f'采集中   {self.recorder.count} 帧   ·   {len(self.events)-self.previous} 个新标记')

    def anchor(self):
        self.epoch = time.monotonic()
        self.offset = self.slider.value()

    def pause(self):
        self.timer.stop()
        self.play.setText('播放')

    def reset(self):
        self.pause()
        self.slider.setValue(0)

    def toggle(self):
        if self.timer.isActive():
            self.pause()
        else:
            if self.slider.value()==self.slider.maximum():
                if self.start is not None:
                    return
                self.reset()
            self.anchor()
            self.timer.start()
            self.play.setText('暂停')

    def tick(self):
        elapsed = (time.monotonic()-self.epoch)*float(self.speed.currentText()[:-1])
        self.slider.setValue(self.offset+int(100*elapsed))
        if self.slider.value()==self.slider.maximum():
            self.pause()
            if self.start is not None:
                self.record_click()

    def open_file(self):
        path,_ = W.QFileDialog.getOpenFileName(self,'选择采集文件',str(core.ROOT.parent/'LegRA'/'records'),'采集记录 (*.npz *.jsonl)')
        if path:
            if path.lower().endswith('.jsonl'):
                self.order,ok=W.QInputDialog.getItem(self,'TRON1 输入','无顺序标记时使用以下四元数顺序，关节按 012 / 456',['wxyz','xyzw'],0,False)
                if not ok:
                    return
            self.load(Path(path))

    def record_click(self):
        if self.start is None:
            if self.slider.value()==self.slider.maximum():
                self.reset()
            self.start = self.slider.value()
            self.recorder = core.Recorder(self.data['source'])
            self.previous = len(self.events)
            self.record.setText('■  停止并保存')
            if not self.timer.isActive():
                self.toggle()
            self.render()
        else:
            self.pause()
            try:
                path = self.recorder.save([(i-self.start,s) for i,s in sorted(self.events)])
                self.recorder = None
            except OSError as err:
                W.QMessageBox.warning(self,'保存失败',str(err))
                return
            self.log.setText('已保存  '+path.name)
            self.log.setToolTip(str(path))
            self.start = None
            self.record.setText('●  开始采集')
        self.mark.setEnabled(self.start is not None)
        for w in (self.slider,self.back,self.source,self.open_btn):
            w.setEnabled(self.start is None)

    def add_event(self):
        self.events.append((self.slider.value(),self.tag.currentText()))
        self.events.sort(key=lambda item:item[0])
        self.render()

    def export(self):
        self.pause()
        path,_ = W.QFileDialog.getSaveFileName(self,'导出整条记录',(self.loaded_path.stem if self.loaded_path else self.data['source'])+'.csv','CSV (*.csv)')
        if not path:
            return
        try:
            with open(path,'w',newline='',encoding='utf-8-sig') as out:
                writer = csv.writer(out)
                writer.writerow('target_ns origin_ns ref_x ref_y ref_z ref_w pred_x pred_y pred_z pred_w error_deg hold_deg gyro_deg alpha p graph_deg online_deg dual_deg slstm_deg equal_deg gap_deg imu_age_ms motor_age_ms held_over_10ms'.split())
                for i,ns in enumerate(self.data['grid']):
                    ages=[(int(ns)-int(self.data[k][i]))/1e6 for k in ('imu_ns','joint_ns')]
                    writer.writerow([ns,ns-50000000 if np.isfinite(self.qpred[i,0]) else '',
                                     *self.data['xyzw'][i],*self.qpred[i],*[v[i] for v in self.stats.values()],*ages,int(max(ages)>10)])
            self.log.setText('已导出  '+Path(path).name)
        except OSError as err:
            W.QMessageBox.warning(self,'导出失败',str(err))

    def closeEvent(self,event):
        if self.start is not None:
            self.record_click()
            if self.start is not None:
                event.ignore()
                return
        self.job.wait()
        event.accept()


if __name__=='__main__':
    app = W.QApplication([])
    window = Console()
    window.showMaximized()
    app.exec()
