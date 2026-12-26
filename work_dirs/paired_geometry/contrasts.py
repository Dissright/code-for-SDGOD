"""Paired image intervals for contrasts used to distinguish the stage and the two decoder inputs."""
import numpy as np
from analyze import out,params,iou,ci_summary,save_csv

d={m:dict(np.load(out/f'{m}.npz')) for m in ('base','gift')}
idx=d['gift']['id'][:,0];cls=d['gift']['id'][:,2];gt=d['gift']['gt']
sz=np.sqrt((gt[:,2:]-gt[:,:2]+1).prod(1))
n=len(d['gift']['images'])
take=np.ones(n,bool)
take[np.random.default_rng(20261129).choice(n,256,replace=False)]=False
ids=np.flatnonzero(take)
weights=np.zeros((800,n),float)
weights[:,ids]=np.random.default_rng(604).multinomial(len(ids),np.full(len(ids),1/len(ids)),size=len(weights))
out_rows=[]
for group,band in [('car_32_48',sz<48),('car_48_96',(sz>=48)&(sz<96)),('car_96plus',sz>=96)]:
    mask=take[idx]&(cls==2)&band
    rows={}
    for m,x in d.items():
        t=params(gt[mask].astype(float))
        o=iou(params(x['best'][mask].astype(float)),t[:,None,None,:])
        h=iou(params(x['hybrid'][mask].astype(float)),t[:,None,:])
        delta=o[:,2]-o[:,0]
        rows[m+'_delta_dense']=delta[:,0]
        rows[m+'_delta_final']=delta[:,-1]
        rows[m+'_extra_at_selection']=delta[:,1]-delta[:,0]
        rows[m+'_extra_through_decoder']=delta[:,-1]-delta[:,1]
        rows[m+'_memory_minus_refs']=h[:,1]-h[:,0]
    rows['gift_minus_base_delta_final']=rows['gift_delta_final']-rows['base_delta_final']
    mat=np.stack(list(rows.values()),1)
    mid,lo,hi=ci_summary(mat,weights,idx[mask],n)
    for i,key in enumerate(rows):
        out_rows.append(dict(group=group,contrast=key,n=int(mask.sum()),mean=mid[i],lo=lo[i],hi=hi[i]))
save_csv('contrasts.csv',out_rows)
