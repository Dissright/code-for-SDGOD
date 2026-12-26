import csv
import math
from pathlib import Path

import numpy as np

out=Path(__file__).resolve().parent
STAGES=['dense','top900','L1','L2','L3','L4','L5','L6']
VIEWS=['clean','low_contrast','defocus']


def params(box):
    return np.concatenate(((box[...,:2]+box[...,2:])/2,box[...,2:]-box[...,:2]),axis=-1)


def iou(box,gt):
    wh=np.maximum(0,np.minimum(box[...,:2]+box[...,2:]/2,gt[...,:2]+gt[...,2:]/2)
                    -np.maximum(box[...,:2]-box[...,2:]/2,gt[...,:2]-gt[...,2:]/2))
    inter=wh.prod(-1)
    return inter/np.maximum(box[...,2:].prod(-1)+gt[...,2:].prod(-1)-inter,1e-9)


def parts(a,b,t):
    # Exact four-component Shapley decomposition of the observed IoU change.
    dims=np.arange(4)
    values={k:iou(np.where((k>>dims)&1,b,a),t) for k in range(16)}
    effects=[]
    for j in dims:
        s=0
        for k in range(16):
            if k&(1<<j):
                continue
            count=bin(k).count('1')
            s+=(values[k|(1<<j)]-values[k])/(4*math.comb(3,count))
        effects.append(s)
    result=np.stack(effects,-1)
    np.testing.assert_allclose(result.sum(-1),values[15]-values[0],atol=1e-7)
    return result


def ci_summary(rows,weights,images,nimgs):
    sums=np.zeros((nimgs,rows.shape[1]))
    np.add.at(sums,images,rows)
    counts=np.bincount(images,minlength=nimgs)
    boot=weights@sums/(weights@counts)[:,None]
    return rows.mean(0),np.percentile(boot,2.5,axis=0),np.percentile(boot,97.5,axis=0)


def save_csv(name,records):
    with (out/name).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(records[0]));w.writeheader();w.writerows(records)


def main():
    stages,swaps,tracks=[],[],[]
    refdata=None
    for model in ('base','gift'):
        d=dict(np.load(out/f'{model}.npz'))
        if refdata:
            for k in ('images','gt','id'):
                np.testing.assert_array_equal(d[k],refdata[k])
        refdata=d
        idx=d['id'][:,0]
        cls=d['id'][:,2]
        nimgs=len(d['images'])
        chosen=np.ones(nimgs,bool)
        chosen[np.random.default_rng(20261129).choice(nimgs,256,replace=False)]=False
        size=np.sqrt((d['gt'][:,2:]-d['gt'][:,:2]+1).prod(1))
        bands={'all':np.ones(len(idx),bool),'car_all':cls==2,'car_32_48':(cls==2)&(size<48),
               'car_48_96':(cls==2)&(size>=48)&(size<96),'car_96plus':(cls==2)&(size>=96),'person':cls==4}
        a=params(d['best'].astype('float64'))
        truth=params(d['gt'].astype('float64'))[:,None,:]
        scores=iou(a,truth[:,None,:,:])
        cross=iou(params(d['hybrid'].astype('float64')),truth)
        split_masks={}
        for split,take in [('main740',chosen),('repeat256',~chosen)]:
            ids=np.flatnonzero(take)
            w=np.zeros((800,nimgs),dtype=float)
            w[:,ids]=np.random.default_rng(604).multinomial(len(ids),np.full(len(ids),1/len(ids)),size=len(w))
            for tag,band in bands.items():
                keep=take[idx]&band
                split_masks[split,tag]=(keep,w,dict(model=model,split=split,group=tag,objects=int(keep.sum()),
                                                   images=len(np.unique(idx[keep]))))
        for vi,v in enumerate(VIEWS[1:],1):
            effect=parts(a[:,0],a[:,vi],truth)
            err=(a[:,vi]-truth)/np.tile(truth[...,2:],2)
            err0=(a[:,0]-truth)/np.tile(truth[...,2:],2)
            delta=scores[:,vi]-scores[:,0]
            inc=np.diff(delta,axis=1,prepend=np.zeros((len(idx),1)))
            vals=np.stack([scores[:,0],scores[:,vi],delta,inc,
                           effect[...,:2].sum(-1),effect[...,2:].sum(-1),
                           *[effect[...,j] for j in range(4)],
                           *[np.abs(err[...,j])-np.abs(err0[...,j]) for j in range(4)],
                           *[err[...,j]-err0[...,j] for j in (2,3)]],-1)
            cols=['clean_iou','view_iou','change','increment','center','size','cx','cy','width','height',
                  'delta_abs_cx','delta_abs_cy','delta_abs_w','delta_abs_h','delta_signed_w','delta_signed_h']
            for (split,tag),(keep,w,desc) in split_masks.items():
                x=vals[keep]
                mean,lo,hi=ci_summary(x.reshape(len(x),-1),w,idx[keep],nimgs)
                for s,st in enumerate(STAGES):
                    r=dict(**desc,view=v,stage=st)
                    for k,col in enumerate(cols):
                        j=s*len(cols)+k
                        r[col],r[col+'_lo'],r[col+'_hi']=mean[j],lo[j],hi[j]
                    stages.append(r)
                # Compare following fixed query slots chosen at B or at L6, within each view.
                for q,kind in enumerate(('best_initial','best_final')):
                    x=d['fixed'][keep][:,[0,vi],q].astype(float)
                    for s,st in enumerate(STAGES[1:]):
                        tracks.append(dict(**desc,view=v,track=kind,stage=st,clean=x[:,0,s].mean(),
                                           perturbed=x[:,1,s].mean(),change=(x[:,1,s]-x[:,0,s]).mean()))
                if v=='defocus':
                    C=scores[:,0,-1];D=scores[:,2,-1]
                    clean_refs,clean_memory=cross.T
                    x=np.stack([C,D,clean_refs,clean_memory,clean_refs-D,clean_memory-D,
                                C-clean_refs-clean_memory+D],-1)
                    mean,lo,hi=ci_summary(x[keep],w,idx[keep],nimgs)
                    r=dict(**desc)
                    for k,col in enumerate(('clean','blur','clean_refs','clean_memory','ref_gain','memory_gain','interaction')):
                        r[col],r[col+'_lo'],r[col+'_hi']=mean[k],lo[k],hi[k]
                    swaps.append(r)
    save_csv('stages.csv',stages)
    save_csv('swaps.csv',swaps)
    save_csv('query_tracks.csv',tracks)


if __name__=='__main__':
    main()
