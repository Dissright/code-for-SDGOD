"""Secondary continuous AP intervals and sensitivity to any one category."""
import csv
import ctypes
import pickle
import sys
from pathlib import Path
import numpy as np
from structure import WORK, OUT, ORDER, VIEWS, MODES, GAINS
from detection import top300
from ap_stats import lib
from errors import label_detections

fn = ctypes.CDLL(str(OUT/'integral.so')).integral
fn.argtypes = lib.voc_ap.argtypes
fn.restype = None


def integral(ids, tp, weights, gt):
    arr = np.empty(len(weights),dtype='float64')
    assert len(ids)==len(tp) and weights.shape[1]==len(gt)
    assert not len(ids) or (ids.min()>=0 and ids.max()<len(gt))
    fn(np.ascontiguousarray(ids,'int32'),np.ascontiguousarray(tp,'uint8'),len(tp),
       weights,np.asarray(gt,'int32'),len(gt),len(weights),arr)
    return arr


def check():
    rng=np.random.default_rng(2)
    tp=rng.integers(0,2,205).astype(bool)
    ids=rng.integers(0,12,len(tp))
    gt=np.bincount(ids[tp],minlength=12)+1
    weights=rng.multinomial(12,[1/12]*12,64).astype('int32')
    for value,w in zip(integral(ids,tp,weights,gt),weights):
        x=np.repeat(tp,w[ids])
        prec=x.cumsum()/np.arange(1,len(x)+1)
        np.testing.assert_allclose(value,100*np.maximum.accumulate(prec[::-1])[::-1][x].sum()/np.dot(w,gt))


def measure(pred,annotations,weights):
    buckets=[[] for _ in range(7)]
    for i,(x,ann) in enumerate(zip(pred,annotations)):
        d=top300(x)
        for c,s,t,n in label_detections(ann,[d[d[:,5]==c,:5] for c in range(7)]):
            buckets[c].append((s,t,np.full(len(s),i,'int32'),n))
    out=[]
    for parts in buckets:
        scores,tags,ids,gt=zip(*parts)
        order=np.argsort(-np.concatenate(scores))
        t=np.concatenate(tags)[order]
        keep=t!=6
        out.append(integral(np.concatenate(ids)[order][keep],t[keep]==0,weights,gt))
    return np.stack(out)


def run(split):
    gain=split.startswith('gain/')
    modes=tuple(GAINS) if gain else MODES
    dest=OUT/'gain' if gain else OUT
    with np.load(OUT/f'{split}.npz') as f:
        ids=f['ids']
        valid=f['valid']
        discrete={m:f[m] for m in ('full',)+modes}
    with (WORK/'size_gift/gift_clean.pkl').open('rb') as f:
        dump=pickle.load(f)
    items=sorted(zip(dump['paths'],dump['results']),key=lambda t:Path(t[0]).name)
    anns=[items[i][1][1] for i in ids]
    n=len(ids)
    weights=np.ones((1001,n),'int32')
    weights[1:]=np.random.default_rng(891).multinomial(n,[1/n]*n,1000)
    weights=weights[valid]
    raw=np.empty((len(ORDER),len(modes),3,900,11),'float32')
    for j in range(0,len(ORDER),16):
        if not np.isin(ORDER[j:j+16],ids).any():
            continue
        with np.load(dest/f'part_{j:04d}.npz') as f:
            np.testing.assert_array_equal(f['modes'],modes)
            np.testing.assert_array_equal(f['idx'],ORDER[j:j+16])
            raw[f['idx']]=f['raw']
    ref=np.load(WORK/'paired_ranking/gift.npy',mmap_mode='r')
    with (OUT/f'{split}.csv').open() as f:
        original={(r['comparison'],r['view']):float(r['continuous_ap50']) for r in csv.DictReader(f)}
    scores={}
    for key in ('full',)+modes:
        pred=ref[ids] if key=='full' else raw[ids,modes.index(key)]
        scores[key]=np.stack([measure(pred[:,i],anns,weights) for i in range(3)])
        np.testing.assert_allclose(scores[key][:,:,0].mean(1),[original[key,v] for v in VIEWS],atol=1e-6)
    np.savez(OUT/f'{split}_integral.npz',ids=ids,**scores)
    with (OUT/f'{split}_sensitivity.csv').open('w',newline='') as f:
        w=csv.writer(f)
        w.writerow(['comparison','view','metric','delta','lo','hi','drop_class_min','drop_class_max',*dump['classes']])
        for key,other in [(m,'full') for m in modes]+([('weak','strong')] if gain else [('project','sym')]):
            for label,data in [('voc',discrete),('integral',scores)]:
                x=data[key]-data[other]
                for v,y in zip((*VIEWS,'low-clean','defocus-clean','mean_shift'),[*x,x[1]-x[0],x[2]-x[0],x[1:].mean(0)-x[0]]):
                    avg=y.mean(0)
                    ci=np.percentile(avg[1:],[2.5,97.5])
                    loo=(y[:,0].sum()-y[:,0])/6
                    w.writerow([key+'-'+other,v,label,avg[0],*ci,loo.min(),loo.max(),*y[:,0]])
                    if label=='integral' and v in VIEWS:
                        print(split,key,other,v,np.round([avg[0],*ci,loo.min(),loo.max()],3),flush=True)


if __name__=='__main__':
    check()
    for split in sys.argv[1:]:
        run(split)
