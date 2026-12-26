"""Check mask budgets, complete shards, and independent geometry recomputation."""
import numpy as np
from regions import out,samples

z=np.load(out/'regions.npz')
index=z['index']
masks=z['masks']
items=samples()
assert len(index)==len({(i,scheme) for i,_,scheme,*_ in index})
for r,m in zip(index,masks):
    n=int(r[-1])
    used=4 if r[2]==0 else 2
    assert np.all(m[:used,:n]>=0) and np.all(m[:used,n:]==-1)
    assert np.all(m[used:]==-1)
    assert len(set(m[:used,:n].ravel()))==used*n
for model in ('base','gift'):
    seen=np.zeros(len(index),bool)
    max_err=0.
    for shard in (0,1):
        d=np.load(out/f'{model}_{shard}.npz')
        ix=d['indices']
        assert not seen[ix].any()
        seen[ix]=True
        ids=index[ix]
        assert (ids[:,0]%2==shard).all()
        gt=np.array([items[int(i)][1][1]['bboxes'][int(g)] for i,g,*_ in ids])[:,None]
        q=d['boxes']
        wh=np.maximum(0,np.minimum(gt[:,:,2:],q[:,:,2:])-np.maximum(gt[:,:,:2],q[:,:,:2]))
        inter=wh.prod(-1)
        expected=inter/((gt[:,:,2:]-gt[:,:,:2]).prod(-1)+(q[:,:,2:]-q[:,:,:2]).prod(-1)-inter)
        np.testing.assert_allclose(expected,d['readings'][:,:,2],atol=1e-6)
        max_err=max(np.nanmax(np.abs(expected-d['readings'][:,:,2])),max_err)
        for name in ('boxes','detections','readings'):
            v=d[name]
            assert np.isfinite(v[:,:2]).all()
            assert np.isfinite(v[ids[:,2]==0,2:]).all()
            assert np.isnan(v[ids[:,2]==1,2:]).all()
    assert seen.all()
    print(model,'complete',seen.sum(),'max IoU difference',max_err)
