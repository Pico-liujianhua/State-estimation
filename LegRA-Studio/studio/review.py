import csv
import numpy as np
from scipy.spatial.transform import Rotation
from PySide6 import QtWidgets as W,QtGui as G,QtCore as C

METHODS={'hold':'姿态保持','gyro':'角速度积分','graph':'冻结 GNN','online':'校正 GRU',
         'dual':'双分支','scalar':'独立 sLSTM','equal':'等权插值','error':'E10'}

def summary(stats):
    rows=[]
    for key,name in METHODS.items():
        values=stats[key]
        v=values[np.isfinite(values)]
        if len(v):
            rows.append([name,len(v),np.sqrt(np.mean(v*v)),v.mean(),np.percentile(v,95),v.max()])
    return rows


def report(parent):
    rows=summary(parent.stats)
    if not rows:
        W.QMessageBox.information(parent,'实验评估','有效帧不足')
        return
    parent.pause()
    dialog=W.QDialog(parent)
    dialog.setWindowTitle('整段评估   /   SO(3) 测地角')
    box=W.QVBoxLayout(dialog)
    title=parent.data.get('coverage',parent.source.currentText())
    box.addWidget(W.QLabel(title+'   ·   机载参考   ·   50 ms   ·   seed 11'))
    names=['预测方法','有效帧','RMSE °','MAE °','P95 °','最大值 °']
    grid=W.QTableWidget(len(rows),len(names))
    grid.setHorizontalHeaderLabels(names)
    grid.verticalHeader().hide()
    grid.setEditTriggers(W.QAbstractItemView.NoEditTriggers)
    grid.horizontalHeader().setSectionResizeMode(W.QHeaderView.Stretch)
    grid.setStyleSheet('QHeaderView::section {background:#23364d;padding:8px} QTableWidget {gridline-color:#22344d}')
    for i,row in enumerate(rows):
        for j,x in enumerate(row):
            item=W.QTableWidgetItem(str(x) if j<2 else f'{x:.5f}')
            item.setTextAlignment(C.Qt.AlignCenter)
            if i==len(rows)-1:
                item.setForeground(G.QColor('#38dfbe'))
            grid.setItem(i,j,item)
    box.addWidget(grid)
    save=W.QPushButton('保存评估表 CSV')
    def export():
        path,_=W.QFileDialog.getSaveFileName(dialog,'保存评估表','E10-summary.csv','CSV (*.csv)')
        if path:
            try:
                with open(path,'w',encoding='utf-8-sig',newline='') as f:
                    writer=csv.writer(f)
                    writer.writerow(['数据', '折', '种子', '时域 ms',*names])
                    for row in rows:
                        writer.writerow([str(parent.loaded_path or title),parent.data['source'],11,50,*row])
            except OSError as exc:
                W.QMessageBox.warning(dialog,'保存失败',str(exc))
    save.clicked.connect(export)
    box.addWidget(save)
    dialog.resize(820,390)
    dialog.exec()


class Body(W.QWidget):
    """Orthographic projection of a schematic chassis, no inferred leg motion."""
    angles=None
    yaw=-.7
    def mousePressEvent(self,ev):
        self.anchor=ev.position().x()
    def mouseMoveEvent(self,ev):
        self.yaw+=(ev.position().x()-self.anchor)*.015
        self.anchor=ev.position().x()
        self.update()
    def paintEvent(self,ev):
        if self.angles is None:
            return
        p=G.QPainter(self)
        p.setRenderHint(G.QPainter.Antialiasing)
        p.translate(self.width()/2,self.height()/2)
        zoom=min(self.width()/4.3,self.height()/3.4)
        view=Rotation.from_euler('zx',[self.yaw,.54])
        def point(v):
            x,y,z=view.apply(v)
            return C.QPointF(x*zoom,-z*zoom)
        p.setPen(G.QPen(G.QColor('#253850'),1))
        for k in np.arange(-2,2.1,.5):
            p.drawLine(point([k,-2,-.95]),point([k,2,-.95]))
            p.drawLine(point([-2,k,-.95]),point([2,k,-.95]))
        for a,color in zip(self.angles,['#79adff','#38dfbe']):
            if not np.isfinite(a).all():
                continue
            r=Rotation.from_euler('xyz',a,degrees=True)
            def draw(points,width=2):
                p.setPen(G.QPen(G.QColor(color),width))
                p.drawPolyline(G.QPolygonF([point(v) for v in r.apply(points)]))
            for z in [-.23,.23]:
                draw([[x,y,z] for x,y in [(-.82,-.5),(.65,-.5),(.94,0),(.65,.5),(-.82,.5),(-.82,-.5)]])
            for x,y in [(-.82,-.5),(.65,-.5),(.94,0),(.65,.5),(-.82,.5)]:
                draw([[x,y,-.23],[x,y,.23]])
            draw([[0,0,.23],[0,0,1.08]],3)
            for y in [-.4,.4]:
                draw([[-.53,y,-.23],[.2,y*1.6,-.58],[-.28,y*1.6,-.95]],3)
                draw([[-.28+.22*np.cos(t),y*1.6,-.95+.22*np.sin(t)] for t in np.linspace(0,2*np.pi,40)])
        p.end()

