"""Paired localization and AP changes versus the native interpolation kernels."""
import csv
import sys
from collections import defaultdict

import numpy as np

from spec import OUT, VIEWS, CONDITIONS, load_sample

sys.path.insert(0, str(OUT.parent/'scale_swap'))
from ap_stats import bootstrap, lib
sys.path.insert(0, str(OUT.parent/'paired_geometry'))
from analyze import params, iou
sys.path.insert(0, str(OUT.parents[1]))
from mmdet.evaluation.functional.mean_ap import tpfp_default


def save(name,rows):
    with (OUT/name).open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def pack(model, indices, items):
    ordered=[]
    for shard in (0,1):
        d=np.load(OUT/f'{model}_{shard}.npz')
        assert d['max_replay_error'] < .002
        assert np.array_equal(d['indices'],indices[shard::2])
        ordered.append(d)
    preds=np.empty((len(indices),len(VIEWS),len(CONDITIONS),300,6),np.float32)
    boxes={}
    for shard,d in enumerate(ordered):
        preds[shard::2]=d['dets']
        boxes.update(zip((tuple(x) for x in d['ids']),d['geometry']))
    keys=[(i,j) for i in indices for j in range(len(items[i][1][1]['bboxes']))]
    assert set(boxes)==set(keys)
    array=np.stack([boxes[k] for k in keys])
    gt=np.concatenate([items[i][1][1]['bboxes'] for i in indices])
    labels=np.concatenate([items[i][1][1]['labels'] for i in indices])
    images=np.repeat(np.arange(len(indices)),[len(items[i][1][1]['bboxes']) for i in indices])
    assert np.isfinite(preds).all() and np.isfinite(array).all()
    return preds,array,gt,labels,images


def small_car_ap(preds,items,weights):
    scores,tags,img,counts=[],[],[],[]
    for i, (pred,(_,(_,ann,_))) in enumerate(zip(preds,items)):
        gt=ann['bboxes'][ann['labels']==2]
        ignore=ann['bboxes_ignore'][ann['labels_ignore']==2]
        det=pred[pred[:,5]==2,:5]
        tp,fp=tpfp_default(det,gt,ignore,.5,[(32**2,48**2)],True)
        scores.append(det[:,4])
        tags.append(np.where(tp[0],1,np.where(fp[0],0,2)).astype('uint8'))
        img.append(np.full(len(det),i,dtype='int32'))
        area=(gt[:,2:]-gt[:,:2]+1).prod(1)
        counts.append(np.count_nonzero((area>=32**2)&(area<48**2)))
    order=np.argsort(-np.concatenate(scores))
    t=np.concatenate(tags)[order]
    keep=t!=2
    im=np.concatenate(img)[order][keep]
    vals=np.empty(len(weights))
    lib.voc_ap(im,t[keep],len(im),weights,np.array(counts,'int32'),len(items),len(weights),vals)
    return vals


def calculate(model,indices,all_items):
    detections,boxes,gt,labels,images=pack(model,indices,all_items)
    items=[all_items[i] for i in indices]
    n=len(indices)
    weights=np.ones((801,n),dtype='int32')
    weights[1:]=np.random.default_rng(700).multinomial(n,np.full(n,1/n),size=800)
    scores=defaultdict(dict)
    gt_wh=gt[:,2:]-gt[:,:2]
    size=np.sqrt((gt_wh+1).prod(1))
    masks={'all':np.ones(len(gt),bool),'small_car':(labels==2)&(size>=32)&(size<48)}
    estimated=params(boxes.astype('float64'))
    actual=params(gt.astype('float64'))[:,None,None]
    overlaps=iou(estimated,actual)
    center=np.linalg.norm((estimated[...,:2]-actual[...,:2])/actual[...,2:],axis=-1)
    for j,view in enumerate(VIEWS):
        for k,cond in enumerate(CONDITIONS):
            p=detections[:,j,k]
            per_class=bootstrap(p,items,np.arange(n),weights)
            scores[view,cond]['map50']=np.nanmean(per_class,axis=0)
            for cls,cname in enumerate(('bus','bike','car','motor','person','rider','truck')):
                scores[view,cond][f'{cname}_ap50']=per_class[cls]
            scores[view,cond]['car_person_truck_ap50']=np.nanmean(per_class[[2,4,6]],axis=0)
            scores[view,cond]['small_car_ap50']=small_car_ap(p,items,weights)
            for group,mask in masks.items():
                im=images[mask]
                denom=weights@np.bincount(im,minlength=n)
                for key,arr in [('iou',overlaps),('center_reduction',-center)]:
                    sums=np.bincount(im,weights=arr[mask,j,k],minlength=n)
                    scores[view,cond][f'{group}_{key}']=(weights@sums)/denom
    summary=[]
    for (view,cond),metrics in scores.items():
        for name,dist in metrics.items():
            ref=scores[view,'native'][name]
            delta=dist-ref
            gap=delta-(scores['clean',cond][name]-scores['clean','native'][name])
            lo,hi=np.nanpercentile(delta[1:],[2.5,97.5])
            glo,ghi=np.nanpercentile(gap[1:],[2.5,97.5])
            summary.append(dict(model=model,view=view,condition=cond,metric=name,
                                value=dist[0],delta=delta[0],lo=lo,hi=hi,
                                gain_over_clean=gap[0],gap_lo=glo,gap_hi=ghi,
                                images=n,gt=len(gt),small_car_gt=int(masks['small_car'].sum())))
    return summary


if __name__=='__main__':
    items,indices=load_sample()
    rows=[]
    for m in ('gift','base'):
        rows.extend(calculate(m,indices,items))
        print('summarized',m,flush=True)
    save('results.csv',rows)
