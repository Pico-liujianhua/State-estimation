from field import *
if __name__=='__main__':
    os.environ['QT_QPA_PLATFORM']='offscreen'
    root=tk.Tk()
    root.withdraw()
    a=App(root)
    a.start(a.demo_path)
    a.forecast()
    process=a.live_process
    t=time.monotonic()
    while not a.model_ready.is_set() and time.monotonic()-t<35 and process.is_alive():
        root.update()
        time.sleep(.003)
    print('ready',a.model_ready.is_set(),time.monotonic()-t,'s',flush=True)
    assert a.model_ready.is_set() and process.is_alive()
    until=time.monotonic()+2
    while time.monotonic()<until:
        root.update()
        time.sleep(.003)
    print('queue',a.pipe.qsize(),a.status.get(),flush=True)
    assert a.pipe.qsize()<150 and a.ready()
    a.close()
    process.terminate()
    process.join(3)
