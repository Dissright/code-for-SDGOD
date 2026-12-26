"""Select paired foreground scores and per-image same-class hard negatives."""
import argparse
import os
import pickle
from pathlib import Path

import numpy as np

out=Path(__file__).resolve().parent
root=out.parents[1]
VIEWS=('clean','low_contrast','defocus')


def iou(boxes,ref):
    extent=np.maximum(0,np.minimum(boxes[:,None,2:],ref[None,:,2:])-
                      np.maximum(boxes[:,None,:2],ref[None,:,:2]))
    intersection=extent.prod(2)
    area=(boxes[:,2:]-boxes[:,:2]).prod(1)
    ref_area=(ref[:,2:]-ref[:,:2]).prod(1)
    return intersection/np.maximum(area[:,None]+ref_area[None,:]-intersection,1e-8)


def spatial_pair(a,b,c):
    # Symmetric shortlist, then choose a persistent hard region in both views.
    ia=np.argsort(-a[:,4+c],kind='stable')[:20]
    ib=np.argsort(-b[:,4+c],kind='stable')[:20]
    eligible=iou(a[ia,:4],b[ib,:4])>=.5
    if not np.any(eligible):
        return np.nan,np.nan
    strength=np.minimum(a[ia,4+c,None],b[ib,4+c][None,:])
    u,v=np.unravel_index(np.where(eligible,strength,-1).argmax(),eligible.shape)
    return a[ia[u],4+c],b[ib[v],4+c]


def main(name):
    with (root/'work_dirs/size_gift/gift_clean.pkl').open('rb') as f:
        dump=pickle.load(f)
    items=sorted(zip(dump['paths'],dump['results']),key=lambda p:Path(p[0]).name)
    arr=np.load(out/f'{name}.npy',mmap_mode='r')
    assert arr.shape==(len(items),3,900,11)
    identifiers=[]
    foreground=[]
    bg_scores=np.full((len(items),3,7),np.nan)
    spatial=np.full((len(items),2,7,2),np.nan)
    for i,(_,(_,ann,_)) in enumerate(items):
        gt=ann['bboxes']
        labels=ann['labels']
        blockers=np.concatenate([gt,ann['bboxes_ignore']])
        values=np.full((len(gt),3,4),np.nan)
        backgrounds=[]
        for vi,pred in enumerate(arr[i]):
            overlaps=iou(pred[:,:4],blockers)
            bg=pred[overlaps.max(axis=1,initial=0)<.1]
            backgrounds.append(bg)
            if len(bg):
                bg_scores[i,vi]=bg[:,4:].max(0)
            for g,cls in enumerate(labels):
                same=np.flatnonzero(labels==cls)
                # Credit a candidate to a single object within the class.
                owned=same[overlaps[:,same].argmax(1)]==g
                ids=np.flatnonzero(owned & (overlaps[:,g]>=.5))
                if len(ids):
                    q=ids[pred[ids,4+cls].argmax()]
                    nearest=ids[overlaps[ids,g].argmax()]
                    values[g,vi]=[pred[q,4+cls],overlaps[q,g],pred[nearest,4+cls],overlaps[nearest,g]]
        for j in range(2):
            for cls in range(7):
                spatial[i,j,cls]=spatial_pair(backgrounds[0],backgrounds[j+1],cls)
        for g,(cls,box) in enumerate(zip(labels,gt)):
            identifiers.append((i,g,cls,np.sqrt((box[2:]-box[:2]+1).prod())))
        foreground.extend(values)
    np.savez_compressed(out/f'{name}_scores.npz',gt=np.array(identifiers),fg=np.array(foreground),bg=bg_scores,
                        spatial=spatial,images=np.array([Path(p).name for p,_ in items]),classes=np.array(dump['classes']))
    print(name,len(items),len(identifiers),'GT;',np.isfinite(bg_scores).all(axis=(1,2)).sum(),'images with all negatives')


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('model',choices=('base','gift'))
    main(parser.parse_args().model)
