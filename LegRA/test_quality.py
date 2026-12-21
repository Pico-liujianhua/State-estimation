import json
import sys
import time
import tempfile
from field import App,HERE,Grid,Calibration,tk,Path
from sync_field import read_field,Align

if __name__=='__main__':
    path=Path(sys.argv[1])
    rows=list(map(json.loads,path.open(encoding='utf8')))
    d=read_field(path,'xyzw')
    assert len(d['grid'])==905 and d['xyzw'][0,3]>.99
    assert all((d['grid']-d[k]).min()>=0 for k in ('imu_ns','joint_ns'))
    assert max((d['grid']-d[k]).max() for k in ('imu_ns','joint_ns'))<=25_000_000
    strict=Grid(limit=10_000_000)
    for row in rows:
        list(strict.feed(row))
    strict.finish()
    assert strict.best==79 and strict.gaps==99
    align=Align()
    for k in ['imu','motor']:
        list(align.feed(dict(next(r for r in rows if r['kind']==k),mono_ns=0)))
    seq=list(align.feed(dict(rows[1],mono_ns=50_000_000)))
    assert [x is not None for x in seq]==[True,True,True,False,False]
    assert align.gaps==1
    moving=Calibration()
    for raw in (HERE/'demo.jsonl').open(encoding='utf8'):
        moving.add(json.loads(raw))
    assert moving.result and not moving.result['ok']
    with tempfile.TemporaryDirectory() as tmp:
        root=tk.Tk()
        root.withdraw()
        app=App(root)
        app.folder=Path(tmp)
        assert app.order.get()=='wxyz'
        app.start(HERE/'demo.jsonl')
        assert app.order.get()=='xyzw'
        app.disconnect()
        assert app.order.get()=='wxyz'
        app.start(path)
        def poll(sec):
            end=time.monotonic()+sec
            while time.monotonic()<end:
                root.update()
                time.sleep(.003)
        poll(1)
        assert app.ready()
        app.calibrate()
        app.record()
        poll(5.7)
        app.save()
        assert app.calibration['ok'] and app.report_path.exists()
        assert next(app.folder.glob('*.calibration.json'))
        assert '角速度零偏' in app.report_path.read_text('utf-8-sig')
        print('OK',app.quality_line['text'],app.calibration)
        app.close()
