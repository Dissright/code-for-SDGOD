"""Disentangle a scale's effect on final localization from its influence on dense proposals."""
import csv
from pathlib import Path
import numpy as np
from summarize import out,root,levels,samples,shapley,write,params,iou

rows=[]
for m in ('base','gift'):
    raw=np.load(out.parent/f'paired_geometry/{m}.npz')
    ids=raw['id']
    gt=raw['gt'].astype(float)
    dst={(i,g):j for j,(i,g,_) in enumerate(ids)}
    vals=np.empty((len(ids),16,2))
    for s in range(2):
        z=np.load(out/f'{m}_{s}.npz')
        index=[dst[tuple(v)] for v in z['ids']]
        vals[index]=iou(params(z['boxes'].astype(float)),params(gt[index])[:,None,None,:])
    small=(ids[:,2]==2)&(np.sqrt((gt[:,2:]-gt[:,:2]+1).prod(1))<48)
    for split in ('main740','repeat256'):
        img=samples(split,len(raw['images']))
        keep=small&np.isin(ids[:,0],img)
        sums=np.zeros((len(raw['images']),16))
        np.add.at(sums,ids[keep,0],vals[keep,:,1]-vals[keep,:,0])
        counts=np.bincount(ids[keep,0],minlength=len(raw['images']))
        w=np.ones((801,len(img)))
        w[1:]=np.random.default_rng(604).multinomial(len(img),np.full(len(img),1/len(img)),size=800)
        diff=shapley((w@sums[img])/(w@counts[img])[:,None])
        for j,block in enumerate(levels):
            lo,hi=np.percentile(diff[1:,j],[2.5,97.5])
            rows.append(dict(model=m,split=split,block=block,final_minus_dense_contribution=diff[0,j],lo=lo,hi=hi))
write('downstream.csv',rows)
