"""Check whether earlier clean-feature restoration has measurable pairwise interactions."""
import csv

import numpy as np

from spec import OUT, ROOT

scale=OUT.parent/'scale_swap'
geom=OUT.parent/'paired_geometry'
rows=[]
for model in ('gift','base'):
    state=np.load(geom/f'{model}.npz')
    truth=state['gt']
    ids=state['id']
    index={tuple(row[:2]):j for j,row in enumerate(ids)}
    size=np.sqrt((truth[:,2:]-truth[:,:2]+1).prod(1))
    n=len(state['images'])
    small=(ids[:,2]==2)&(size>=32)&(size<48)
    boxes=np.empty((len(ids),16,4),np.float64)
    for shard in (0,1):
        values=np.load(scale/f'{model}_{shard}.npz')
        ix=[index[tuple(x)] for x in values['ids']]
        boxes[ix]=values['boxes'][:,:,1]
    gt=truth[:,None]
    wh=np.maximum(np.minimum(boxes[:,:,2:],gt[:,:,2:])-np.maximum(boxes[:,:,:2],gt[:,:,:2]),0)
    inter=wh.prod(-1)
    iou=inter/np.maximum((gt[:,:,2:]-gt[:,:,:2]).prod(-1)+(boxes[:,:,2:]-boxes[:,:,:2]).prod(-1)-inter,1e-8)
    repeat=np.zeros(n,bool)
    repeat[np.random.default_rng(20261129).choice(n,256,replace=False)]=True
    for split,select in [('main740',~repeat),('repeat256',repeat)]:
        imgs=np.flatnonzero(select)
        take=small & select[ids[:,0]]
        ap=np.load(scale/f'{model}_{split}_ap_bootstrap.npy')
        # Same paired images are used for all metrics and masks.
        weights=np.ones((801,len(imgs)))
        weights[1:]=np.random.default_rng(167).multinomial(len(imgs),np.full(len(imgs),1/len(imgs)),size=800)
        sums=np.zeros((n,16))
        np.add.at(sums,ids[take,0],iou[take])
        count=np.bincount(ids[take,0],minlength=n)
        g=(weights@sums[imgs])/(weights@count[imgs])[:,None]
        for inverse,xx in [('mAP50',np.nanmean(ap,axis=0)),('small_car_iou',g)]:
            for m,k,a,b in [(1,4,7,15),(4,8,15,23),(1,8,7,23)]:
                # Factorial interaction with the two remaining inputs left defocused.
                joint=xx[:,m|k]-xx[:,0]
                diff=joint-(xx[:,m]-xx[:,0])-(xx[:,k]-xx[:,0])
                lo,hi=np.percentile(diff[1:],[2.5,97.5])
                rows.append(dict(model=model,split=split,metric=inverse,level_a=a,level_b=b,
                                 gain_a=xx[0,m]-xx[0,0],gain_b=xx[0,k]-xx[0,0],
                                 joint_gain=joint[0],interaction=diff[0],lo=lo,hi=hi))
with (OUT/'scale_pairs.csv').open('w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=rows[0])
    w.writeheader()
    w.writerows(rows)
