"""Image-cluster bootstrap of the cross-image, within-class foreground/background ranking change."""
import csv
from pathlib import Path

import numpy as np

out=Path(__file__).resolve().parent
models=('base','gift')
views=('low_contrast','defocus')


def risks(gt,positives,negatives,mask,chosen,weights):
    """All ordered pairs from different images and the same class, weighted by both image multiplicities."""
    win=np.zeros((4,len(weights)))
    denom=np.zeros(len(weights))
    for cls in np.unique(gt[mask,2]).astype(int):
        rows=np.flatnonzero(mask & (gt[:,2]==cls))
        img=gt[rows,0].astype(int)
        neg=negatives[:,cls]
        ids=np.flatnonzero(chosen & np.isfinite(neg).all(1))
        if not len(rows) or not len(ids):
            continue
        nw=weights[:,ids]
        pw=weights[:,img]
        same_present=np.isin(img,ids)
        self_w=weights[:,img]*same_present
        denom+=np.sum(pw*(nw.sum(1)[:,None]-self_w),axis=1)
        for n_view in range(2):
            order=np.argsort(neg[ids,n_view],kind='stable')
            ordered=neg[ids[order],n_view]
            cdf=np.pad(np.cumsum(nw[:,order],axis=1),((0,0),(1,0)))
            for p_view in range(2):
                pos=positives[rows,p_view]
                lower=np.searchsorted(ordered,pos,'left')
                upper=np.searchsorted(ordered,pos,'right')
                # Count higher-scoring negatives, with half credit for exact ties.
                count=cdf[:,-1:]-0.5*(cdf[:,lower]+cdf[:,upper])
                same=neg[img,n_view]
                count-=self_w*((same>pos)+0.5*(same==pos))
                win[2*p_view+n_view]+=np.sum(pw*count,axis=1)
    return np.divide(100*win,denom,out=np.full_like(win,np.nan),where=denom>0)


def main():
    data={m:dict(np.load(out/f'{m}_scores.npz')) for m in models}
    gt=data['gift']['gt']
    assert np.array_equal(data['base']['gt'],gt)
    assert np.array_equal(data['base']['images'],data['gift']['images'])
    n=len(data['gift']['images'])
    prior=np.zeros(n,bool)
    prior[np.random.default_rng(20261129).choice(n,256,replace=False)]=True
    # Reproduce the previous stage benchmark's image split.
    names=set()
    with (out.parent/'query_stages/gift_objects.csv').open() as f:
        names={r['image'] for r in csv.DictReader(f) if r['domain']=='clean'}
    assert names.issubset(set(data['gift']['images'][prior]))
    groups={'all_objects':np.ones(len(gt),bool),'car_all':gt[:,2]==2,
            'car_32_48':(gt[:,2]==2)&(gt[:,3]>=32)&(gt[:,3]<48),
            'car_48_96':(gt[:,2]==2)&(gt[:,3]>=48)&(gt[:,3]<96),
            'car_96plus':(gt[:,2]==2)&(gt[:,3]>=96),'person':gt[:,2]==4}
    results=[]
    differences=[]
    for split,chosen in [('new740',~prior),('previous256',prior)]:
        # Same resample for both branches, for foreground and negative images, and for both models.
        rng=np.random.default_rng(94317)
        ids=np.flatnonzero(chosen)
        weights=np.zeros((601,n),np.int32)
        weights[0,ids]=1
        weights[1:,ids]=rng.multinomial(len(ids),np.full(len(ids),1/len(ids)),size=600)
        for vi,view in enumerate(views,1):
            for variant in ('best_score','same_background_region','best_iou','iou_002'):
                if split=='previous256' and variant!='best_score':
                    continue
                fi=2 if variant=='best_iou' else 0
                masks={}
                for m in models:
                    fg=data[m]['fg']
                    a,b=fg[:,0,fi+1],fg[:,vi,fi+1]
                    threshold=.02 if variant=='iou_002' else .05
                    masks[m]=np.isfinite(a)&np.isfinite(b)&(np.abs(a-b)<=threshold)
                shared=chosen[gt[:,0].astype(int)]&masks['base']&masks['gift']
                for group,group_mask in groups.items():
                    if variant!='best_score' and group not in ('car_all','car_32_48','car_96plus'):
                        continue
                    mask=shared & group_mask
                    if not mask.any():
                        continue
                    risk_d={}
                    for m in models:
                        positive=data[m]['fg'][:,[0,vi],fi]
                        if variant=='same_background_region':
                            neg=data[m]['spatial'][:,vi-1].copy()
                            other='base' if m=='gift' else 'gift'
                            neg[~np.isfinite(data[other]['spatial'][:,vi-1])]=np.nan
                        else:
                            neg=data[m]['bg'][:,[0,vi],:].transpose(0,2,1)
                        # Bound memory for comparisons involving thousands of GT.
                        risk=np.concatenate([risks(gt,positive,neg,mask,chosen,w)
                                             for w in np.array_split(weights,16)],axis=1)
                        clean,bg_only,fg_only,both=risk
                        delta=both-clean
                        # Symmetric decomposition of the change in pairwise error probability.
                        fg_effect=.5*((fg_only-clean)+(both-bg_only))
                        bg_effect=delta-fg_effect
                        lo,hi=np.nanpercentile(delta[1:],[2.5,97.5])
                        eligible=chosen[gt[:,0].astype(int)] & group_mask
                        row=dict(split=split,view=view,variant=variant,group=group,model=m,
                                 total_gt=int(eligible.sum()),paired_gt=int(mask.sum()),
                                 positive_images=len(np.unique(gt[mask,0])),
                                 clean_error=clean[0],changed_error=both[0],delta_pp=delta[0],lower=lo,upper=hi,
                                 fg_contribution=fg_effect[0],bg_contribution=bg_effect[0])
                        results.append(row)
                        risk_d[m]=delta
                    diff=risk_d['gift']-risk_d['base']
                    lo,hi=np.nanpercentile(diff[1:],[2.5,97.5])
                    differences.append(dict(split=split,view=view,variant=variant,group=group,
                                            delta_gift_minus_base=diff[0],lower=lo,upper=hi))
    for name,table in [('ranking_results',results),('model_differences',differences)]:
        with (out/(name+'.csv')).open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=table[0])
            w.writeheader()
            w.writerows(table)


if __name__=='__main__':
    main()
