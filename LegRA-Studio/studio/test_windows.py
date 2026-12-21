from app import *
from tempfile import TemporaryDirectory
app=W.QApplication([])
w=Console()
w.setAttribute(C.Qt.WA_DontShowOnScreen)
w.show()
W.QMessageBox.warning=lambda *args:print(args)

def wait():
    while not w.isEnabled():
        app.processEvents()
        time.sleep(.01)
    app.processEvents()
wait()
w.slider.setValue(7600)
app.processEvents()
w.grab().save('../preview.png')
print(w.rmse['error'][7600])
from review import summary
assert len(summary(w.stats))==8
with TemporaryDirectory() as tmp:
    core.CAPTURES=Path(tmp)
    for i in (1,2,0):
        w.tabs.button(i).click()
        app.processEvents()
    w.speed.setCurrentIndex(4)
    w.record.click()
    w.mark.click()
    w.epoch-=1
    w.tick()
    w.pause()
    w.render()
    assert w.recorder.count==w.slider.value()-7600+1
    w.record.click()
    file=next(Path(tmp).glob('*.npz'))
    n=w.slider.value()-7600+1
    w.load(file)
    wait()
    assert len(w.t)==n and w.events==[(0,'上楼')]
    w.toggle()
    w.epoch-=3
    w.tick()
    assert not w.timer.isActive() and w.slider.value()==n-1
    assert np.isfinite(w.stats['error'][24:]).all()
    w.reset()
    w.record.click()
    w.pause()
    w.record.click()
    short=max(Path(tmp).glob('*.npz'),key=lambda p:p.name)
    w.load(short)
    wait()
    assert len(w.t)==1 and np.isnan(w.pred).all()
    print('OK',n)
    w.load(core.ROOT.parent/'LegRA'/'demo.jsonl')
    wait()
    assert w.data['field'] and len(w.t)==2243
    print(w.rmse['error'][-1])
    target=Path(tmp)/'test.csv'
    W.QFileDialog.getSaveFileName=lambda *args:(str(target),'')
    w.export()
    with target.open(encoding='utf-8-sig') as f:
        rows=list(csv.reader(f))
    assert len(rows)==2244 and len(rows[-1])==len(rows[0])
    def save_table():
        d=app.activeModalWidget()
        d.findChild(W.QPushButton).click()
        d.accept()
    C.QTimer.singleShot(150,save_table)
    report(w)
    assert len(target.read_text(encoding='utf-8-sig').splitlines())==9
    print('CSV OK')
w.close()


