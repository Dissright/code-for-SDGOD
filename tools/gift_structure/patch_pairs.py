"""Cross-image ranking on original disturbed boxes with GT and distractor image held fixed."""
import argparse
import pickle
from pathlib import Path
import numpy as np
from patch_replay_report import read, row, write_csv, contrasts
from patch_spec import DEST,MODES,FIRST
from structure import WORK,ORDER,VIEWS
from errors import overlap


def candidates(boxes,scores,ann):
    # Score sources share boxes. Within each target, a distinct maximum is TP.
    # Every other non-ignored score is eligible for the strongest same-class FP.
    n=len(ann['labels'])
    boxes_gt=np.concatenate([ann['bboxes'],ann['bboxes_ignore']])
    labels=np.concatenate([ann['labels'],ann['labels_ignore']])
    ov=overlap(boxes,boxes_gt)
    out=np.full((len(scores),n),np.nan)
    negative=np.full((len(scores),7),np.nan)
    for c in np.unique(ann['labels']):
        same=np.flatnonzero(labels==c)
        nearest=same[ov[:,same].argmax(1)]
        hit=ov[np.arange(len(boxes)),nearest]>=.5
        x=scores[:,:,c].copy()
        x[:,hit&(nearest>=n)]=-np.inf
        for g in same[same<n]:
            pool=np.flatnonzero(hit&(nearest==g))
            if len(pool):
                best=pool[x[:,pool].argmax(1)]
                out[:,g]=x[np.arange(len(x)),best]
                x[np.arange(len(x)),best]=-np.inf
        negative[:,c]=x.max(1)
        assert np.isfinite(negative[:,c]).all()
    return out,negative


def compare(pos,neg,source,other,w):
    # Same target in the positive image and same other image in all views.
    # Each view and intervention reselects the strongest eligible TP and FP.
    assert (np.diff(source)>=0).all() and np.isfinite(pos).all() and np.isfinite(neg).all()
    idx,start=np.unique(source,return_index=True)
    mask=source[:,None]!=other[None,:]
    left=w[:,idx].astype(float)
    right=w[:,other].astype(float)
    def total(z):
        z=np.add.reduceat(z*mask,start,axis=0)
        return ((left@z)*right).sum(1)
    denom=total(np.ones_like(mask,dtype=float))
    assert denom[0]==mask.sum() and denom.min()>0
    def wins(a,b):
        return (a[:,None]>b[None,:]).astype(float)+.5*(a[:,None]==b[None,:])
    def rate(a,b):
        return 100*total(wins(a,b))/denom
    out={}
    clean=wins(pos[0],neg[0])
    origin=wins(pos[1],neg[1])
    out['clean']=100*total(clean)/denom
    out['native']=100*total(origin)/denom
    for i,name in enumerate(MODES,2):
        changed=wins(pos[i],neg[i])
        out[name]=100*total(changed)/denom
        if name!='both':
            continue
        p=rate(pos[i],neg[1])
        f=rate(pos[1],neg[i])
        out['via_positive']=(p-out['native']+out[name]-f)/2
        out['via_negative']=(f-out['native']+out[name]-p)/2
        out['recovered']=100*total(np.maximum(changed-origin,0))/denom
        out['broken']=100*total(np.maximum(origin-changed,0))/denom
        out['net_on_clean_wins']=100*total((changed-origin)*clean)/denom
        out['net_on_clean_losses']=100*total((changed-origin)*(1-clean))/denom
        for a,b in [('via_positive','via_negative'),('net_on_clean_wins','net_on_clean_losses')]:
            np.testing.assert_allclose(out[a]+out[b],out[name]-out['native'],atol=1e-8)
        np.testing.assert_allclose(out['recovered']-out['broken'],out[name]-out['native'],atol=1e-8)
    out['clean-native']=out['clean']-out['native']
    return contrasts(out),int(denom[0])


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--end',type=int,default=len(ORDER))
    end=parser.parse_args().end
    suffix='' if end==len(ORDER) else f'_partial_{end-FIRST}'
    ids,raw,_=read(end)
    ref=np.load(WORK/'paired_ranking/gift.npy',mmap_mode='r')[ids]
    with (WORK/'size_gift/gift_clean.pkl').open('rb') as fp:
        dump=pickle.load(fp)
    items=sorted(zip(dump['paths'],dump['results']),key=lambda t:Path(t[0]).name)
    anns=[items[i][1][1] for i in ids]
    labels=np.concatenate([a['labels'] for a in anns])
    owner=np.repeat(np.arange(len(ids)),[len(a['labels']) for a in anns])
    w=np.ones((1001,len(ids)),'int32')
    w[1:]=np.random.default_rng(891).multinomial(len(ids),[1/len(ids)]*len(ids),1000)
    rows=[['view','term','value','lo','hi','loo_min','loo_max',*dump['classes']]]
    sizes=[['view','category','targets','negative_images','pairs']]
    results=[]
    for v,view in enumerate(VIEWS[1:]):
        pos,neg=[],[]
        for j,ann in enumerate(anns):
            b=ref[j,v+1]
            x=candidates(ref[j,0,:,:4],ref[j,0:1,:,4:],ann)
            y=candidates(b[:,:4],np.concatenate([b[None,:,4:],raw[j,v,:,:,11:]]),ann)
            pos.append(np.concatenate([x[0],y[0]]))
            neg.append(np.concatenate([x[1],y[1]]))
        pos=np.concatenate(pos,axis=1)
        neg=np.stack(neg,axis=1)
        eligible=np.isfinite(pos).all(0)
        assert np.array_equal(np.isfinite(pos[1:]),np.broadcast_to(np.isfinite(pos[1]),pos[1:].shape))
        per_class=[]
        for c,category in enumerate(dump['classes']):
            sel=eligible&(labels==c)
            other=np.unique(owner[labels==c])
            per_class.append((sel,other,c,category))
        results.append((view,per_class,pos,neg))
    good=np.ones(len(w),bool)
    for view,per_class,pos,neg in results:
        for sel,other,c,category in per_class:
            good&=(w[:,np.unique(owner[sel])].sum(1)>0)&((w[:,other]>0).sum(1)>1)
    if not suffix:
        assert good.all()
    print('paired resamples',good.sum()-1,flush=True)
    arrays={}
    for view,per_class,pos,neg in results:
        metrics=[]
        for sel,other,c,category in per_class:
            values,count=compare(pos[:,sel],neg[:,other,c],owner[sel],other,w[good])
            sizes.append([view,category,int(sel.sum()),len(other),count])
            metrics.append(values)
        arrays[view]={k:np.stack([r[k] for r in metrics]) for k in metrics[0]}
    arrays['defocus-low']={k:a-arrays['low_contrast'][k] for k,a in arrays['defocus'].items()}
    for view,values in arrays.items():
        for term,arr in values.items():
            values_row=row(arr)
            rows.append([view,term,*values_row])
            if term in ('clean-native','both-native','both-scale','via_positive','via_negative'):
                print(view,term,np.round(values_row[:3],3),flush=True)
    write_csv(DEST/f'pairs{suffix}.csv',rows)
    write_csv(DEST/f'pair_counts{suffix}.csv',sizes)


if __name__=='__main__':
    main()
