"""Check the last-layer geometry gap under border, crowding and object ownership restrictions."""
import csv
import pickle
import sys
from PIL import Image

import numpy as np
from analyze import out,parts,params,iou,ci_summary,save_csv
root=out.parents[1]
sys.path.insert(0,str(root/'work_dirs/paired_ranking'))
from measure import iou as overlaps

def main():
    with (root/'work_dirs/size_gift/gift_clean.pkl').open('rb') as f:
        dump=pickle.load(f)
    items=sorted(zip(dump['paths'],dump['results']),key=lambda r:r[0].split('/')[-1])
    n=len(items)
    selected=np.ones(n,bool)
    selected[np.random.default_rng(20261129).choice(n,256,replace=False)]=False
    ids=np.flatnonzero(selected)
    w=np.zeros((800,n),float)
    w[:,ids]=np.random.default_rng(604).multinomial(len(ids),np.full(len(ids),1/len(ids)),size=len(w))
    output=[]
    for m in ('base','gift'):
        raw=np.load(root/f'work_dirs/paired_ranking/{m}.npy',mmap_mode='r')
        rows=[]
        for i,(path,(_,ann,_)) in enumerate(items):
            if not selected[i]:
                continue
            gt=ann['bboxes']
            labels=ann['labels']
            size=np.sqrt((gt[:,2:]-gt[:,:2]+1).prod(1))
            use=np.flatnonzero((labels==2)&(size>=32)&(size<48))
            if not len(use):
                continue
            with Image.open(root/path) as img:
                width,height=img.size
            boxes=np.concatenate([gt,ann['bboxes_ignore']])
            crowd=overlaps(gt[use],boxes)
            crowd[np.arange(len(use)),use]=0
            clean_area=crowd.max(1)<.1
            border=np.minimum(gt[use,:2],np.array([width,height])-gt[use,2:]).min(1)>=8
            all_boxes=[]
            for vi in (0,2):
                pred=raw[i,vi,:,:4]
                ov=overlaps(pred,gt)
                same=np.flatnonzero(labels==2)
                owner=same[ov[:,same].argmax(1)]
                vals=ov[:,use]
                owned=np.where(owner[:,None]==use,vals,-1)
                best=pred[vals.argmax(0)]
                assigned=pred[owned.argmax(0)].copy()
                assigned[owned.max(0)<=0]=np.nan
                all_boxes.append((best,assigned))
            for j,g in enumerate(use):
                for tag,keep,typ in [('all',True,0),('interior',border[j],0),('isolated',clean_area[j],0),
                                      ('interior_isolated',border[j] and clean_area[j],0),('owned',True,1)]:
                    a,b=(q[typ][j] for q in all_boxes)
                    if keep and np.isfinite(a).all() and np.isfinite(b).all():
                        rows.append((tag,i,gt[g],a,b))
        for tag in sorted({r[0] for r in rows}):
            sub=[r for r in rows if r[0]==tag]
            im=np.array([r[1] for r in sub])
            gt,a,b=[params(np.asarray([r[k] for r in sub],dtype=float)) for k in (2,3,4)]
            phi=parts(a,b,gt)
            mat=np.stack([iou(a,gt),iou(b,gt),phi.sum(1),phi[:,:2].sum(1),phi[:,2:].sum(1)],1)
            mean,lo,hi=ci_summary(mat,w,im,n)
            rec=dict(model=m,subset=tag,n=len(sub))
            for j,col in enumerate(('clean','blur','delta','center','size')):
                rec[col],rec[col+'_lo'],rec[col+'_hi']=mean[j],lo[j],hi[j]
            output.append(rec)
    save_csv('sensitivity.csv',output)
    for rec in output:
        if rec['model']=='gift':
            print(rec['subset'],rec['n'],*[round(rec[k],4) for k in ('delta','center','size')])

if __name__=='__main__':
    main()
