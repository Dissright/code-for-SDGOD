"""Symmetric control: condition on one model being correct in clean images."""
import numpy as np,csv,pickle
from pathlib import Path
from scipy.optimize import linear_sum_assignment
out=Path(__file__).resolve().parent
with (out.parent/'size_gift/gift_clean.pkl').open('rb') as f:dump=pickle.load(f)
items=sorted(zip(dump['paths'],dump['results']),key=lambda row:Path(row[0]).name)
r=np.load(out/'gift.npz')['rec'];im,gt,y=r[0,:,:3].astype(int).T
sz=np.array([np.sqrt(np.prod(np.diff(items[i][1][1]['bboxes'][g].reshape(2,2),axis=0)+1)) for i,g in zip(im,gt)])
with (out/'paired_correction.csv').open('w') as f:
 w=csv.writer(f);w.writerow('reference focus original_cases pairs view focus_wrong both_group_wrong mean_advantage focus_margin_gap mean_focus_iou_gap'.split())
 for ref,focus in [('off','gift'),('gift','off'),('base','gift'),('gift','base'),('diag','gift'),('gift','diag')]:
  r=np.load(out/(focus+'.npz'))['rec'];a,b=[np.load(out/(m+'_cls.npy')) for m in (ref,focus)];ok=np.isfinite(a+b).all((1,2));d=(a[:,:,0]==y[:,None])*2+(b[:,:,0]==y[:,None]);case=ok&(d[:,0]==1);pool=ok&(d[:,0]==3)
  x=np.stack([np.log(sz),b[:,0,2],r[0,:,7],r[0,:,6]],axis=1);pairs=[]
  for c in range(7):
   u=np.where(case&(y==c))[0];v=np.where(pool&(y==c))[0];dist=np.abs(x[u,None]-x[v])/[np.log(1.5),.1,.1,.1];cost=(dist**2).sum(2);cost[(dist>1).any(2)]=1e6
   rows,cols=linear_sum_assignment(cost);pairs.extend((u[i],v[j]) for i,j in zip(rows,cols) if cost[i,j]<1e6)
  ix,iy=np.array(pairs).T
  for t in range(3):w.writerow([ref,focus,case.sum(),len(ix),t,sum(d[ix,t]%2==0),sum(d[iy,t]%2==0),np.mean(b[case,t,2]-a[case,t,2]),np.mean(b[ix,t,2]-b[iy,t,2]),np.mean(r[t,ix,7]-r[t,iy,7])])
