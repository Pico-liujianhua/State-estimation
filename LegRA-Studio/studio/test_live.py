from live import *
from sync_field import DEMO
import json
q=queue.Queue()
for s in DEMO.read_text('utf8').splitlines()[:900]:
    q.put(json.loads(s))
q.put(None)
original=W.QApplication.exec
success=[]
def check(app):
    w=next(w for w in app.topLevelWidgets() if 'LegRA Live' in w.windowTitle())
    w.setAttribute(C.Qt.WA_DontShowOnScreen)
    start=time.monotonic()
    def test():
        items=[item.text() for item in w.findChildren(W.QLabel)]
        if any('数据源已停止' in x or '预测已停止' in x for x in items) or time.monotonic()-start>30:
            print(items[-2:],flush=True)
            print([x for x in items if 'RMSE' in x],flush=True)
            w.grab().save('../live.png')
            success.append(any('425 帧' in x for x in items))
            app.quit()
        else:
            C.QTimer.singleShot(100,test)
    C.QTimer.singleShot(150,test)
    return original()
W.QApplication.exec=check
from compute_live import compute
out=queue.Queue()
compute('xyzw',q,out,None)
run('本地演示','xyzw',out,True)
assert success==[True],success
