"""Paired geometric changes and exact four-input Shapley values for all subsets."""
import csv
import itertools
import math
import sys
from pathlib import Path

import numpy as np

out=Path(__file__).resolve().parent
root=out.parents[1]
sys.path.insert(0,str(out.parent/'paired_geometry'))
from analyze import params,iou

levels=(7,11,15,23)


def shapley(values):
    result=[]
    for level in range(4):
        marginal=np.zeros_like(values[...,0],dtype=float)
        for mask in range(16):
            if mask & (1<<level):
                continue
            n=bin(mask).count('1')
            marginal+=(values[...,mask|(1<<level)]-values[...,mask])/(4*math.comb(3,n))
        result.append(marginal)
    y=np.stack(result,-1)
    np.testing.assert_allclose(y.sum(-1),values[...,15]-values[...,0],atol=1e-7)
    return y


def samples(split,n):
    chosen=np.ones(n,bool)
    chosen[np.random.default_rng(20261129).choice(n,256,replace=False)]=False
    return np.flatnonzero(chosen if split=='main740' else ~chosen)


def write(name,rows):
    with (out/name).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0])
        w.writeheader();w.writerows(rows)


def geometry():
    rows=[];subsets=[];contrasts=[]
    for model in ('gift','base'):
        prev=dict(np.load(out.parent/f'paired_geometry/{model}.npz'))
        ids=prev['id']
        n=len(prev['images'])
        gt=prev['gt'].astype(float)
        size=np.sqrt((gt[:,2:]-gt[:,:2]+1).prod(1))
        t=params(gt)
        allboxes=np.empty((len(gt),16,2,4),dtype='float32')
        seen=np.zeros(len(gt),dtype=bool)
        index={(i,g):k for k,(i,g,_) in enumerate(ids)}
        for s in range(2):
            z=np.load(out/f'{model}_{s}.npz')
            pick=[index[tuple(v)] for v in z['ids']]
            assert not seen[pick].any()
            seen[pick]=True
            allboxes[pick]=z['boxes']
        assert seen.all()
        for mask,vi in [(0,2),(15,0)]:
            # Best-IoU ties may pick a different box, but best IoU must match.
            prev_iou=iou(params(prev['best'][:,vi][:,[0,-1]].astype(float)),t[:,None])
            new_iou=iou(params(allboxes[:,mask].astype(float)),t[:,None])
            assert np.max(np.abs(prev_iou-new_iou))<1e-5
        for stage in ('dense','last'):
            b=params(allboxes[:,:,0 if stage=='dense' else 1,:].astype(float))
            dif=b-t[:,None]
            center=np.linalg.norm(dif[:,:,:2]/t[:,None,2:],axis=2)
            metrics={'iou':iou(b,t[:,None]),'center_norm':center,
                     'center_pixels':np.linalg.norm(dif[:,:,:2],axis=2),
                     'size_error':np.abs(dif[:,:,2:]/t[:,None,2:]).mean(2)}
            groups={'all':np.ones(len(gt),bool),'car_32_48':(ids[:,2]==2)&(size<48),
                    'car_48_96':(ids[:,2]==2)&(size>=48)&(size<96),
                    'car_96plus':(ids[:,2]==2)&(size>=96),'person':ids[:,2]==4}
            for split in ('main740','repeat256'):
                img=samples(split,n)
                w=np.zeros((801,n))
                w[0,img]=1
                w[1:,img]=np.random.default_rng(604).multinomial(len(img),np.full(len(img),1/len(img)),size=800)
                for group,g in groups.items():
                    keep=g & np.isin(ids[:,0],img)
                    images=ids[keep,0]
                    count=np.bincount(images,minlength=n)
                    common=dict(model=model,stage=stage,split=split,group=group,n=int(keep.sum()))
                    for metric,val in metrics.items():
                        sums=np.zeros((n,16))
                        np.add.at(sums,images,val[keep])
                        means=(w@sums)/(w@count)[:,None]
                        attribution=shapley(means)
                        for mask in range(16):
                            subsets.append(dict(**common,metric=metric,mask=mask,mean=means[0,mask]))
                        for k,level in enumerate(levels):
                            for effect,delta in [('restore_one',means[:,1<<k]-means[:,0]),
                                                 ('remove_one',means[:,15]-means[:,15^(1<<k)]),
                                                 ('shapley',attribution[:,k])]:
                                lo,hi=np.percentile(delta[1:],[2.5,97.5])
                                rows.append(dict(**common,metric=metric,block=level,effect=effect,mean=delta[0],lo=lo,hi=hi))
                        for a,bidx in itertools.combinations(range(4),2):
                            diff=attribution[:,a]-attribution[:,bidx]
                            lo,hi=np.percentile(diff[1:],[2.5,97.5])
                            contrasts.append(dict(**common,metric=metric,block_a=levels[a],block_b=levels[bidx],
                                                  mean=diff[0],lo=lo,hi=hi))
    write('geometry.csv',rows);write('geometry_subsets.csv',subsets);write('geometry_contrasts.csv',contrasts)


if __name__=='__main__':
    geometry()
