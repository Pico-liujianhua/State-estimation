import field
from field import App, HERE, Session, tk, mp, time, json, Path
from tempfile import TemporaryDirectory


def probe(model,q):
    def fail(robot,ip,send):
        assert all(callable(getattr(robot,name)) for name in
                   ('subscribeImuData','subscribeRobotState','subscribeSensorJoy'))
        raise RuntimeError('offline '+model)
    field.subscribe=fail
    field.worker(None,None,q,mp.Event(),mp.Value('i',0),model)


if __name__=='__main__':
    for model in ['TRON1','TRON2']:
        q=mp.Queue()
        p=mp.Process(target=probe,args=(model,q))
        p.start()
        assert q.get(timeout=6)['message']=='offline '+model
        p.join(3)
        assert p.exitcode==0,p.exitcode
        q.close()
        print(model,'SDK offline OK')
    with TemporaryDirectory() as tmp:
        root=tk.Tk()
        root.geometry('1040x660')
        a=App(root)
        root.geometry('1040x660')
        errors=[]
        root.report_callback_exception=lambda *err:errors.append(err)
        def pump(sec):
            until=time.monotonic()+sec
            while time.monotonic()<until:
                root.update()
                time.sleep(.005)
        pump(.3)
        assert all(s.canvas.find_all() for s in a.scopes)
        a.models[1].invoke()
        assert a.model.get()=='TRON2'
        a.models[0].invoke()
        a.folder=Path(tmp)
        sample=Session(a.folder,'synthetic','test','TRON2')
        for line in (HERE/'demo.jsonl').open(encoding='utf8'):
            r=json.loads(line)
            if r['mono_ns']>3e9:
                break
            if r['kind']=='motor':
                r.pop('q_indices')
                r['q']*=3
                r['motor_names']=['very_long_joint_name_'+str(i) for i in range(18)]
            sample.write(r)
        sample.finish(0)
        a.start(sample.path)
        pump(.9)
        assert a.model.get()=='TRON2' and a.ready(),a.status.get()
        a.record()
        path=a.session.path
        scope=a.scopes[1]
        scope.next.invoke()
        pump(.25)
        assert scope.page==1 and '#6' in scope.labels[0]['text']
        assert scope.labels[-1].winfo_ismapped()
        scope.toggle(1)
        scope.choice.set('关节速度')
        pump(.25)
        a.save()
        assert json.loads(path.open(encoding='utf8').readline())['model']=='TRON2'
        a.disconnect()
        assert a.model.get()=='TRON1'
        a.close()
        assert not errors,errors
        print('18 channels / replay / recording / resizing OK')
