"""Same-grid probe and cross-level restoration summaries."""
import csv
import sys

import numpy as np

from spec import OUT, ROOT, BLOCKS, CONDITIONS, load_sample
sys.path.insert(0,str(OUT.parent/'scale_swap'))
from ap_stats import bootstrap,lib
sys.path.insert(0,str(OUT.parent/'paired_geometry'))
from analyze import params,iou
sys.path.insert(0,str(ROOT))
from mmdet.evaluation.functional.mean_ap import tpfp_default


def write(name,rows):
    with (OUT/name).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)


def estimate(x):
    lo,hi=np.nanpercentile(x[1:],[2.5,97.5])
    return dict(value=x[0],lo=lo,hi=hi)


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



def gt_metrics(y,p,c):
    b=np.exp(np.clip(p[...,2:4],-3,4))
    gt_width=np.exp(y[:,None,None,2:4])
    loc=np.linalg.norm(p[...,:2]-y[:,None,None,:2],axis=-1)
    box=np.concatenate([p[...,:2],b],axis=-1)
    base=np.concatenate([y[:,None,None,:2],gt_width],axis=-1)
    return {
        'readout_iou':iou(box,base),
        'center_error_cells':loc,
        'class_accuracy':(p[...,4:].argmax(-1)==c[:,None,None]).astype(float),
    }


def by_image_values(values,mask,im,weights):
    count=np.bincount(im[mask],minlength=weights.shape[1])
    nums=np.zeros((weights.shape[1],int(np.prod(values.shape[1:]))))
    np.add.at(nums,im[mask],values[mask].reshape(count.sum(),-1))
    return ((weights@nums)/(weights@count)[:,None]).reshape((len(weights),*values.shape[1:]))


def main():
    items,images=load_sample()
    subset=[items[i] for i in images]
    rows=[];contrasts=[];probe=[];differences=[];alignment=[]
    n=len(images)
    weights=np.ones((1001,n),dtype='int32')
    weights[1:]=np.random.default_rng(62447).multinomial(n,np.full(n,1/n),size=1000)
    gt=np.concatenate([a[1][1]['bboxes'] for a in subset])
    cls=np.concatenate([a[1][1]['labels'] for a in subset])
    im=np.repeat(np.arange(n),[len(a[1][1]['labels']) for a in subset])
    size=np.sqrt((gt[:,2:]-gt[:,:2]+1).prod(1))
    small=(cls==2)&(size>=32)&(size<48)
    common={'all':np.ones(len(gt),bool),'small_car':small,
            'car_48_96':(cls==2)&(size>=48)&(size<96),
            'car_96plus':(cls==2)&(size>=96)}
    ids=[(i,g) for i,(_,(_,a,_)) in zip(images,subset) for g in range(len(a['labels']))]
    for model in ('gift','base'):
        loaded=[dict(np.load(OUT/f'{model}_{s}.npz')) for s in range(2)]
        assert all(np.array_equal(d['idx'],images[s::2]) for s,d in enumerate(loaded))
        lookup={tuple(ij):(s,i) for s,d in enumerate(loaded) for i,ij in enumerate(d['ids'])}
        assert set(lookup)==set(ids)
        def extract(key):
            return np.stack([loaded[s][key][i] for s,i in (lookup[ij] for ij in ids)])
        info=extract('probes')
        truth=extract('targets')
        actual=params(gt.astype(float))[:,None,:]
        boxes=params(extract('boxes').astype(float))
        measures={'best_iou':iou(boxes,actual),
                  'negative_center_error':-np.linalg.norm((boxes[...,:2]-actual[...,:2])/actual[...,2:],axis=-1)}
        boot_det={}
        for metric,values in measures.items():
            for tag,sel in common.items():
                stats=by_image_values(values,sel,im,weights)
                boot_det[metric,tag]=stats
        preds=np.empty((n,len(CONDITIONS),300,6),np.float32)
        for s,d in enumerate(loaded):
            preds[s::2]=d['pred']
        mAP=[];ap_small=[];freq=[]
        for k in range(len(CONDITIONS)):
            per=bootstrap(preds[:,k],subset,np.arange(n),weights)
            mAP.append(np.nanmean(per,axis=0))
            freq.append(np.nanmean(per[[2,4,6]],axis=0))
            ap_small.append(small_car_ap(preds[:,k],subset,weights))
        for name,values in [('map50',mAP),('car_person_truck_ap50',freq),('small_car_ap50',ap_small)]:
            boot_det[name,'all']=np.stack(values,axis=-1)
        for (metric,tag),stats in boot_det.items():
            for k,cond in enumerate(CONDITIONS):
                rows.append(dict(model=model,metric=metric,group=tag,cond=cond,score=stats[0,k],
                                 **estimate(stats[:,k]-stats[:,0])))
            comparisons=[]
            # Fix the receiving route and vary the donor, or fix the donor and vary the receiving route.
            for receptor in BLOCKS:
                for a,b in ((7,15),(7,23),(15,23)):
                    comparisons.append((f'd{a}_r{receptor}',f'd{b}_r{receptor}'))
            for donor in BLOCKS:
                for a,b in ((7,15),(7,23),(15,23)):
                    comparisons.append((f'd{donor}_r{a}',f'd{donor}_r{b}'))
            comparisons.extend((f'matched{b}_r15','matched15_r15') for b in (7,23))
            comparisons.append(('d15_r15','shift15_r15'))
            for a,b in comparisons:
                diff=stats[:,CONDITIONS.index(a)]-stats[:,CONDITIONS.index(b)]
                contrasts.append(dict(model=model,metric=metric,group=tag,a=a,b=b,**estimate(diff)))
        for metric,values in gt_metrics(truth,info,cls).items():
            for tag,mask in common.items():
                stats=by_image_values(values,mask,im,weights)
                for j,block in enumerate(BLOCKS):
                    for v,view in enumerate(('clean','defocus')):
                        probe.append(dict(model=model,group=tag,metric=metric,view=view,block=block,
                                          level_grid=40,objects=int(mask.sum()),**estimate(stats[:,v,j])))
                for a,b in ((0,1),(0,2),(1,2)):
                    comparison=stats[:,:,a]-stats[:,:,b]
                    for view,diff in zip(('clean','defocus','defocus_minus_clean'),
                                         (comparison[:,0],comparison[:,1],comparison[:,1]-comparison[:,0])):
                        differences.append(dict(model=model,group=tag,metric=metric,view=view,
                                                a=BLOCKS[a],b=BLOCKS[b],**estimate(diff)))
        align=np.concatenate([d['alignment'] for d in loaded])
        for k,(a,b) in enumerate((a,b) for a in BLOCKS for b in BLOCKS):
            r=align[:,k]
            alignment.append(dict(model=model,donor=a,recipient=b,
                                  clean_r2=1-r[:,0].sum()/r[:,1].sum() if a!=b else 1,
                                  delta_rel_mse=r[:,2].mean(),delta_energy_ratio=r[:,3].mean()))
        print(model,len(images),'images',len(gt),'GT',small.sum(),'small car',flush=True)
    for name,table in [('results.csv',rows),('contrast.csv',contrasts),('linear_probe.csv',probe),
                       ('probe_contrasts.csv',differences),('alignment.csv',alignment)]:
        write(name,table)


if __name__=='__main__':
    main()
