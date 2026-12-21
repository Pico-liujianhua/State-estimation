import time,queue,threading,traceback
from collections import deque
import numpy as np
from scipy.spatial.transform import Rotation
from PySide6 import QtWidgets as W,QtCore as C
import pyqtgraph as pg
from sync_field import Align
from ui_common import STYLE,TEAL,GOLD,BLUE,line,label,table



def run(source,order,output,replay):
    app=W.QApplication([])
    window=W.QWidget()
    window.setStyleSheet(STYLE)
    window.setWindowTitle('LegRA Live   /   TRON1 · E10')
    window.resize(980,690)
    root=W.QVBoxLayout(window)
    root.setContentsMargins(22,18,22,16)
    bar=line(root)
    label(bar,'LegRA   /   LIVE',TEAL,22)
    bar.addStretch()
    label(bar,f'{source}    ·    {order}    ·    +50 ms    ·    upstairs1 / 11',BLUE)
    head=line(root,card=True)
    angles=label(head,'等待数据…','#f1f6fe',16)
    angles.setMinimumWidth(320)
    head.addStretch()
    from review import Body
    body=Body()
    body.setFixedSize(165,110)
    body.setToolTip('机身旋转示意 · 蓝 当前 / 绿 未来 50 ms')
    head.addWidget(body)
    head.addStretch()
    stats=label(head,'',TEAL,16)
    plots=[]
    for title in ('横滚 °','俯仰 °','偏航 °','融合权重'):
        p=pg.PlotWidget(background='#111e30')
        root.addWidget(p,1)
        p.setLabel('left',title)
        p.getAxis('left').setWidth(68)
        p.showGrid(x=True,y=True,alpha=.18)
        plots.append([p.plot(pen=pg.mkPen(color,width=1.8)) for color in (BLUE,TEAL)])
    p.setLabel('bottom','距最新有效帧 / s')
    p.setYRange(0,1)
    label(root,'姿态曲线   蓝  机载参考    绿  50 ms 前预测值        |        权重   蓝  GRU 占比 α    绿  主干优势概率 p',BLUE)
    msg=label(root,'正在载入 E10 模型…',GOLD)
    rows=deque(maxlen=600)
    n=0
    ss=0.
    last=time.monotonic()
    def redraw():
        nonlocal n,ss,last
        updated=False
        while not output.empty():
            v=output.get()
            if isinstance(v,str):
                msg.setText(v)
                last=None
                continue
            if v['seq']==1:
                rows.clear()
                n=0
                ss=0.
            if 'error' in v:
                n+=1
                ss+=v['error']**2
            rows.append(v)
            updated=True
            last=time.monotonic()
        if not updated:
            if last and rows and time.monotonic()-last>1:
                msg.setText('暂无新预测  ·  检查采集连接')
            return
        r=rows[-1]
        a,b=Rotation.from_quat([r['ref'],r['pred']]).as_euler('xyz',degrees=True)
        body.angles=(a,b)
        body.update()
        angles.setText(table([('轴','当前','未来 50 ms')]+[(k,f'{x:.2f}°',f'{y:.2f}°') for k,x,y in zip(('横滚','俯仰','偏航'),a,b)]))
        score=(f'{np.sqrt(ss/n):.4f}°' if n else '—')
        stats.setText(f'连续段 RMSE    {score}      {n} 帧\n候选间距    {r["gap"]:.3f}°\nα   {r["alpha"]:.3f}     p   {r["p"]:.3f}')
        if last:
            extra='回放数据' if replay else f'接收到输出  {r["latency"]:.1f} ms'+('   ·   已超过预测时域' if r['latency']>=50 else '')
            msg.setText(f'单帧计算  {r["ms"]:.2f} ms     /     {extra}     /     10 ms 网格')
        t=(np.arange(len(rows))-len(rows)+1)/100
        ref=np.unwrap(Rotation.from_quat([v['ref'] for v in rows]).as_euler('xyz'),axis=0)*180/np.pi
        pred=Rotation.from_quat([v.get('matched',v['ref']) for v in rows]).as_euler('xyz',degrees=True)
        pred=ref+(pred-ref+180)%360-180
        for j,v in enumerate(rows):
            if 'matched' not in v:
                pred[j]=np.nan
        for j in range(3):
            plots[j][0].setData(t,ref[:,j])
            plots[j][1].setData(t,pred[:,j])
        for curve,k in zip(plots[3],('alpha','p')):
            curve.setData(t,[v[k] for v in rows])
    timer=C.QTimer(window,interval=80)
    timer.timeout.connect(redraw)
    timer.start()
    window.show()

    app.exec()


