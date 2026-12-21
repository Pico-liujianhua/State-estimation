from PySide6 import QtWidgets as W
TEAL, BLUE, GOLD = '#38dfbe','#79adff','#ffbd70'
NAMES = ['楼梯 2','山路','玫瑰园','植物园','上楼 1','楼梯 1 · 训练来源']
STYLE = """
QWidget {background:#0a111d;color:#e6eef9;font:14px "Microsoft YaHei UI"}
QFrame#card {background:#111e30;border:1px solid #23354b;border-radius:12px}
QLabel {background:transparent}
QPushButton,QComboBox {background:#1b2d43;border:1px solid #304660;border-radius:6px;padding:7px 13px}
QPushButton:hover,QComboBox:hover {background:#284460}
QPushButton:checked,QPushButton#play {background:#38dfbe;color:#071d23;font-weight:bold}
QPushButton#record {color:#ff9a96;border-color:#85444d}
QPushButton:disabled,QComboBox:disabled {color:#708399}
QSlider::groove:horizontal {background:#273b55;height:6px;border-radius:3px}
QSlider::sub-page:horizontal {background:#38dfbe}
QSlider::handle:horizontal {background:white;width:14px;margin:-4px 0;border-radius:7px}
"""
def line(parent, vertical=False, card=False):
    panel = W.QFrame()
    if card:
        panel.setObjectName('card')
    layout = (W.QVBoxLayout if vertical else W.QHBoxLayout)(panel)
    m = 10 if card else 0
    layout.setContentsMargins(m,m,m,m)
    layout.setSpacing(10)
    parent.addWidget(panel)
    return layout


def label(row, title, color='#a0b4cc', size=14):
    widget = W.QLabel(title)
    widget.setStyleSheet(f'color:{color};font-size:{size}px')
    row.addWidget(widget)
    return widget


def button(row, title, fn):
    b = W.QPushButton(title)
    b.clicked.connect(fn)
    row.addWidget(b)
    return b


def combo(row, values):
    w = W.QComboBox()
    w.addItems(values)
    row.addWidget(w)
    return w


def table(rows):
    return '<table width="100%">'+''.join(
        f'<tr><td>{k}</td><td align="right" style="color:{BLUE}">{a}</td>'
        f'<td align="right" style="color:{TEAL}">{b}</td></tr>' for k,a,b in rows)+'</table>'


