from stream import *
for name in e.RECORDS:
    d=core.original(name)
    s=Stream(name)
    n=400
    r=core.infer({k:v[:n] if isinstance(v,np.ndarray) else v for k,v in d.items()})
    raw=[s.push(x,q) for x,q in zip(d['x'][:n],d['xyzw'][:n])][19:]
    diff=e.distance(R.from_quat([v['pred'] for v in raw[:-5]]),R.from_quat(r['pred']))
    print(name,'max deg',diff.max(),'median/p95 ms',np.percentile([v['ms'] for v in raw],[50,95]),flush=True)
    assert diff.max()<.0001
    for k in ('alpha','p'):
        np.testing.assert_allclose([v[k] for v in raw[:-5]],r[k],atol=.0002)

