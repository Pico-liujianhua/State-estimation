from field import *
from tempfile import TemporaryDirectory
from types import SimpleNamespace

class Fake:
    def init(self,ip):
        return True
    def subscribeImuData(self,fn):
        fn(SimpleNamespace(stamp=123,gyro=[1,2,3],acc=[0]*3,quat=[1,0,0,0]))
    def subscribeRobotState(self,fn):
        fn(SimpleNamespace(stamp=125,q=[1]*8,dq=[0]*8,tau=[2]*8,motor_names=['m']*8))
    def subscribeSensorJoy(self,fn):
        fn(SimpleNamespace(stamp=126,axes=[1],buttons=[0]))


if __name__=='__main__':
    mp.set_start_method('spawn')
    rows=[]
    subscribe(Fake(),'10.192.1.2',rows.append)
    assert [x['stamp'] for x in rows]==[123,125,126]
    with TemporaryDirectory() as folder:
        root=tk.Tk()
        app=App(root)
        app.folder=Path(folder)
        app.start(HERE/'demo.jsonl')
        def pump(sec):
            end=time.monotonic()+sec
            while time.monotonic()<end:
                root.update()
                time.sleep(.005)
        pump(1)
        assert app.ready(),app.status.get()
        app.record()
        pump(.5)
        app.mark('进入楼梯')
        pump(.5)
        app.save()
        file=next(Path(folder).glob('*.jsonl'))
        rows=[json.loads(s) for s in file.read_text(encoding='utf8').splitlines()]
        print(rows[-1])
        assert rows[-1]['counts']['imu']>60 and rows[-1]['queue_drops']==0
        assert any(r.get('label')=='进入楼梯' for r in rows)
        app.start(file)
        pump(2)
        print(app.status.get())
        assert app.status.get()=='回放结束'
        app.close()
