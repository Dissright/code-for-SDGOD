"""Check the B vs A comparison's sensitivity to each class and report continuous AP."""
from pathlib import Path
import numpy as np,sys,pickle,csv
out=Path(__file__).resolve().parent
sys.path.insert(0,str(out.parent/'query_stages'))
from errors import label_detections
parts=sorted(out.glob('part_*.npz'))
idx=np.concatenate([np.load(p)['idx'] for p in parts]);preds=np.concatenate([np.load(p)['preds'] for p in parts])
with (out.parent/'size_gift/gift_clean.pkl').open('rb') as f: dump=pickle.load(f)
items=sorted(zip(dump['paths'],dump['results']),key=lambda row:Path(row[0]).name)
def integral(start,stop,m,t):
    groups=[[] for _ in range(7)]
    for i,q in zip(idx[start:stop],preds[start:stop,m,t]):
        for c,s,typ,n in label_detections(items[i][1][1],[q[q[:,5]==k,:5] for k in range(7)]):
            groups[c].append((s[typ!=6],typ[typ!=6],n))
    ap=[]
    for group in groups:
        scores,tags,ns=zip(*group);tp=np.concatenate(tags)[np.argsort(-np.concatenate(scores))]==0
        prec=np.maximum.accumulate((tp.cumsum()/np.arange(1,len(tp)+1))[::-1])[::-1]
        ap.append(prec[tp].sum()/sum(ns)*100)
    return np.mean(ap)
for split,lo,hi in [('repeat256',0,256),('main740',256,996),('all996',0,996)]:
    if not (out/f'{split}.npy').exists():continue
    x=np.load(out/f'{split}.npy')[:,:,:,0];delta=x[1]-x[0];loo=(delta.sum(1,keepdims=True)-delta)/6
    change=[integral(lo,hi,1,t)-integral(lo,hi,0,t) for t in range(3)]
    print(split,'LOO',np.round(loo.min(1),2),np.round(loo.max(1),2),'integral',np.round(change,2))
    with (out/f'{split}_sensitivity.csv').open('w') as f:
        w=csv.writer(f);w.writerow(['view','omit_one_min','omit_one_max','integral_delta'])
        w.writerows(zip(('clean','low_contrast','defocus'),loo.min(1),loo.max(1),change))
