"""Cached raw predictions -> VOC AP and per-instance quantities, all source only."""
import numpy as np,sys,pickle,torch
from pathlib import Path
out=Path(__file__).resolve().parent
sys.path.insert(0,str(out.parent/'scale_swap'))
from ap_stats import bootstrap
from errors import label_detections
with (out.parent/'size_gift/gift_clean.pkl').open('rb') as f: dump=pickle.load(f)
items=sorted(zip(dump['paths'],dump['results']),key=lambda row:Path(row[0]).name)
n=len(items); assert n==996
first=np.sort(np.random.default_rng(20261129).choice(n,256,replace=False))
order=np.r_[first,np.setdiff1d(np.arange(n),first)]
anns=[x[1][1] for x in items]
weights=np.ones((1001,n),dtype='int32');weights[1:]=np.random.default_rng(891).multinomial(n,np.full(n,1/n),size=1000)
def iou(boxes,ref):
    extent=np.maximum(0,np.minimum(boxes[:,None,2:],ref[None,:,2:])-np.maximum(boxes[:,None,:2],ref[None,:,:2]))
    inter=extent.prod(2)
    a=(boxes[:,2:]-boxes[:,:2]).prod(1)
    b=(ref[:,2:]-ref[:,:2]).prod(1)
    return inter/np.maximum(a[:,None]+b[None,:]-inter,1e-8)
def unpack(x):
    scores,k=torch.from_numpy(x[:,4:].copy()).flatten().topk(300)
    k=k.numpy()
    return np.column_stack([x[k//7,:4],scores.numpy(),k%7]).astype('float32')
def single(raw):
    det=np.stack([unpack(x) for x in raw]); scores=[]; neg=[];rec=[]
    for i,(ann,x) in enumerate(zip(anns,raw)):
        labs=ann['labels'];gt=ann['bboxes'];b=np.concatenate((gt,ann['bboxes_ignore']))
        ix=iou(x[:,:4],b);bg=x[ix.max(1,initial=0)<.1,4:];assert len(bg)>0
        neg.append(bg.max(0)); sc=x[:,4:]; best=sc.max(1); label=sc.argmax(1)
        for g,c in enumerate(labs):
            same=np.flatnonzero(labs==c)
            owned=same[ix[:,same].argmax(1)]==g
            ok=owned & (ix[:,g]>=.5)
            q=np.argmax(np.where(ok,best,-1))
            rec.append([i,g,c,ix[:,g].max(),ok.any(),label[q]==c if ok.any() else np.nan,sc[ok,c].max(initial=0),ix[q,g] if ok.any() else np.nan])
    ap=bootstrap(det,items,range(n),weights)
    sub=np.stack([bootstrap(det,items,idx,np.ones((1,len(idx)),dtype='int32'))[:,0] for idx in (first,order[256:])])
    # Continuous interpolated AP at each positive, same VOC assignments.
    buckets=[[] for _ in range(7)]
    for ann,d in zip(anns,det):
        for c,s,t,ng in label_detections(ann,[d[d[:,5]==k,:5] for k in range(7)]):
            buckets[c].append((s[t!=6],t[t!=6],ng))
    integral=[]
    for bucket in buckets:
        s,t,ng=zip(*bucket);tp=np.concatenate(t)[np.argsort(-np.concatenate(s))]==0
        envelope=np.maximum.accumulate((tp.cumsum()/np.arange(1,len(tp)+1))[::-1])[::-1]
        integral.append(envelope[tp].sum()*100/sum(ng))
    return dict(ap=ap,sub=sub,integral=integral,rec=rec,neg=neg)
for name in sys.argv[1:]:
    if name in ['base','gift']:
        raw=np.load(out.parent/f'paired_ranking/{name}.npy',mmap_mode='r')
    else:
        parts=sorted(out.glob('part_*.npz')); ids=np.concatenate([np.load(p)['idx'] for p in parts]);assert np.array_equal(ids,order)
        raw=np.concatenate([np.load(p)['raw'][:,['off','rot','diag'].index(name)] for p in parts])[np.argsort(ids)]
    ss=[single(raw[:,v]) for v in range(3)]
    print(name,[round(q['ap'][:,0].mean(),3) for q in ss],flush=True)
    np.savez(out/f'{name}.npz',**{k:np.array([q[k] for q in ss]) for k in ss[0]})
