"""VOC07 paired comparison. Keep the two source subsets separate as a replication check."""
import numpy as np,sys,pickle,csv
from pathlib import Path
out=Path(__file__).resolve().parent
sys.path.insert(0,str(out.parent/'scale_swap'))
from ap_stats import bootstrap
with (out.parent/'size_gift/gift_clean.pkl').open('rb') as f: dump=pickle.load(f)
items=sorted(zip(dump['paths'],dump['results']),key=lambda row:Path(row[0]).name)
parts=sorted(out.glob('part_*.npz'))
def cat(key):return np.concatenate([np.load(p)[key] for p in parts])
idx=cat('idx'); preds=cat('preds'); errors=cat('errors')
first=np.sort(np.random.default_rng(20261129).choice(len(items),256,replace=False))
assert np.array_equal(idx,np.r_[first,np.setdiff1d(np.arange(len(items)),first)][:len(idx)])
print(len(idx),'replays',len(errors),'errors',errors.max(0),flush=True)
classes='bus bike car motor person rider truck'.split()
for split,lo,hi in [('repeat256',0,256),('main740',256,996),('all996',0,996)]:
    if len(idx)<hi or (out/(split+'.csv')).exists():continue
    n=hi-lo; sub=[items[i] for i in idx[lo:hi]]
    weights=np.ones((1001,n),dtype='int32')
    weights[1:]=np.random.default_rng(891).multinomial(n,np.full(n,1/n),size=1000)
    scores=np.array([[bootstrap(preds[lo:hi,m,t],sub,range(n),weights) for t in range(3)] for m in range(4)])
    np.save(out/f'{split}.npy',scores)
    counts=np.bincount(np.concatenate([r[1][1]['labels'] for r in sub]),minlength=7)
    print(split,counts,flush=True)
    with (out/f'{split}_classes.csv').open('w') as f:
        w=csv.writer(f);w.writerow(['class','n','mode','clean','low_contrast','defocus'])
        for c,cls in enumerate(classes):
            for j,mode in enumerate('ABCD'):w.writerow([cls,counts[c],mode,*scores[j,:,c,0]])
    a,b,c,d=scores.mean(axis=2)
    print(np.round(scores.mean(axis=2)[:,:,0],3),flush=True)
    effects={'B-A':b-a,'C-A':c-a,'D-A':d-a,'B-D':b-d,'C-D':c-d,'D-C':d-c,'interaction':(b-a)-(d-c)}
    with (out/(split+'.tmp')).open('w') as f:
        w=csv.writer(f);w.writerow(['comparison','measure','points','lo','hi'])
        for k,(x,y,z) in effects.items():
            for label,q in zip(('clean','low_contrast','defocus','mean_perturbed','low_relative','defocus_relative','mean_relative'),(x,y,z,(y+z)/2,y-x,z-x,(y+z)/2-x)):
                valid=q[1:][np.isfinite(q[1:])];assert len(valid)>970
                w.writerow([k,label,q[0],*np.percentile(valid,[2.5,97.5])])
    (out/(split+'.tmp')).replace(out/(split+'.csv'))
