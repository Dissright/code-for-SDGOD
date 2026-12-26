"""Clean-corrected object comparisons on cached source predictions."""
import csv,numpy as np,pickle
from pathlib import Path
from scipy.optimize import linear_sum_assignment
out=Path(__file__).resolve().parent
with (out.parent/'size_gift/gift_clean.pkl').open('rb') as f: dump=pickle.load(f)
items=sorted(zip(dump['paths'],dump['results']),key=lambda row:Path(row[0]).name)
r=np.load(out/'gift.npz')['rec'];im,gt,y=r[0,:,:3].astype(int).T
sz=np.array([np.sqrt(np.prod(np.diff(items[i][1][1]['bboxes'][g].reshape(2,2),axis=0)+1)) for i,g in zip(im,gt)])
b=np.load(out/'gift_cls.npy')
with (out/'correction.csv').open('w') as f:
 w=csv.writer(f);w.writerow('control pick eligible corrected view both_wrong gift_only control_only both_correct matched corrected_group_misses control_group_misses'.split())
 for m in ('off','diag','base'):
  a=np.load(out/(m+'_cls.npy')); ok=np.isfinite(a+b).all((1,2));assert np.array_equal(np.load(out/(m+'.npz'))['rec'][0,:,:3],r[0,:,:3]);
  for p in (0,1):
   d=(a[:,:,p]==y[:,None])*2+(b[:,:,p]==y[:,None]);case=ok&(d[:,0]==1); pool=ok&(d[:,0]==3)
   x=np.stack([np.log(sz),b[:,0,2],r[0,:,7]],axis=1)
   pairs=[]
   for c in range(7):
    u=np.where(case&(y==c))[0];v=np.where(pool&(y==c))[0]
    dist=np.abs(x[u,None]-x[v])/[np.log(1.5),.1,.1]
    cost=(dist**2).sum(2);cost[(dist>1).any(2)]=1e6
    rows,cols=linear_sum_assignment(cost)
    pairs.extend((u[i],v[j]) for i,j in zip(rows,cols) if cost[i,j]<1e6)
   ix,iy=np.array(pairs).T
   for t in [1,2]:
    w.writerow([m,p,ok.sum(),case.sum(),t,*np.bincount(d[case,t],minlength=4),len(ix),sum(d[ix,t]%2==0),sum(d[iy,t]%2==0)])
