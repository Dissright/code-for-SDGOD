import numpy as np,sys,pickle,csv
from pathlib import Path
out=Path(__file__).resolve().parent
sys.path.insert(0,str(out.parent/'scale_swap'))
from ap_stats import bootstrap
with (out.parent/'size_gift/gift_clean.pkl').open('rb') as f: dump=pickle.load(f)
items=sorted(zip(dump['paths'],dump['results']),key=lambda row:Path(row[0]).name)
a=np.load(out/'probe.npz'); idx=a['idx']; preds=a['preds']; tv=a['tv']; n=len(idx)
ref=[np.load(out.parent/f'scale_swap/gift_{s}_pred.npy',mmap_mode='r') for s in (0,1)]
diff=np.abs(preds[:,0]-np.stack([ref[i%2][i//2,[15,0]] for i in idx]))
print(n,'max diff',diff.max(), 'unmatched images',np.any(diff>0,axis=(1,2,3)).sum(),flush=True)
anns=[items[i] for i in idx]; counts=np.bincount(np.concatenate([row[1][1]['labels'] for row in anns]),minlength=7); print(counts)
if counts.min()==0:sys.exit()
w=np.ones((1001,n),dtype='int32');w[1:]=np.random.default_rng(891).multinomial(n,np.full(n,1/n),size=len(w)-1)
ap=np.array([[bootstrap(preds[:,m,t],anns,range(n),w) for t in range(2)] for m in range(5)])
macro=ap.mean(axis=2); effect=macro-macro[0]; valid=np.isfinite(macro[0,0]);print('valid',valid[1:].sum())
rows=[]
for m,name in enumerate('ABCDE'):
    row={'mode':name,'clean':macro[m,0,0],'defocus':macro[m,1,0]}
    for k,x in zip(['d_clean','d_defocus','d_robustness'],[effect[m,0],effect[m,1],effect[m,1]-effect[m,0]]):
        row[k]=x[0];row[k+'_lo'],row[k+'_hi']=np.nanpercentile(x[1:],[2.5,97.5])
    for j,b in enumerate((8,15,23)):row[f'tv{b}']=tv[:,m,j].mean()
    print(name,np.round(list(row.values())[1:],5));rows.append(row)
if n==256:
    with (out/'summary.csv').open('w') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0].keys());writer.writeheader();writer.writerows(rows)
    np.save(out/'by_class_bootstrap.npy',ap)
