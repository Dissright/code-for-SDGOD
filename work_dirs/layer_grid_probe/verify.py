"""Validate sample pairing, probe fit provenance, and same-layer restoration."""
import numpy as np

from spec import OUT, BLOCKS, SLOTS, CONDITIONS, load_sample

items,idx=load_sample()
for name in ('base','gift'):
    path=OUT/f'{name}_fit.npz'
    fit=np.load(path)
    assert len(set(fit['image_ids']))==192
    assert not set(fit['image_ids'])&{items[i][0].split('/')[-1].split('.')[0] for i in idx}
    seen=[]
    diff=[]
    for s in (0,1):
        d=np.load(OUT/f'{name}_{s}.npz')
        assert np.array_equal(d['idx'],idx[s::2])
        assert np.isfinite(d['boxes']).all() and np.isfinite(d['probes']).all()
        seen.extend(d['ids'].tolist())
        for source,slot in zip(BLOCKS,SLOTS):
            k=CONDITIONS.index(f'd{source}_r{source}')
            for old_shard in (0,1):
                which=d['idx']%2==old_shard
                baseline=np.load(OUT.parent/f'scale_swap/{name}_{old_shard}_pred.npy',mmap_mode='r')
                expected=baseline[d['idx'][which]//2,1<<slot]
                actual=d['pred'][which,k]
                np.testing.assert_allclose(actual,expected,atol=1e-6)
                diff.append(float(np.max(abs(actual-expected))))
    assert len(seen)==len({tuple(x) for x in seen})==1754
    print(name,'1754 matched GT, same-layer score replay',max(diff))
