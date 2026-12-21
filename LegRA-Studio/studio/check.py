from engine import *
from tempfile import TemporaryDirectory
for name in SOURCES:
    d=original(name)
    r=infer(d)
    if name in e.RECORDS:
        with np.load(e.OUT/f'trace_{name}.npz') as f:
            diff=e.distance(Rotation.from_quat(r['pred']),Rotation.from_quat(f['graph_slstm_xyzw_11']))
            print(name,len(diff),diff.max(),flush=True)
            assert diff.max()<1e-6
    with TemporaryDirectory() as folder:
        clip=reopen(capture(d,50,180,[(60,'测试')],Path(folder)))
        assert clip['events']==[(10,'测试')]
        for k in FIELDS:
            np.testing.assert_array_equal(clip[k],d[k][50:181])
        assert len(infer(clip)['error'])==107
