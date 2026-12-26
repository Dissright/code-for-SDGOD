"""Within-instance associations of common-direction changes with detector scores."""
import csv
import pickle
from pathlib import Path

import numpy as np
from axes import ORDER, OUT, WORK, PILOT, axis, read
from link import slope
from detection import iou

DEST = OUT/'controls'


def measure(raw, ann, gt):
    labs = ann['labels']
    scores = raw[:,4:]
    ov = iou(raw[:,:4],ann['bboxes'])
    result = []
    for g in gt:
        c = labs[g]
        same = np.flatnonzero(labs==c)
        ok = (same[ov[:,same].argmax(1)]==g) & (ov[:,g]>=.5)
        valid = scores[ok]
        result.append([valid[:,c].max(initial=0),valid.max(initial=0),ov[:,g].max()])
    return result


def collect():
    with (WORK/'size_gift/gift_clean.pkl').open('rb') as f:
        dump=pickle.load(f)
    items=sorted(zip(dump['paths'],dump['results']),key=lambda p:Path(p[0]).name)
    full=np.load(WORK/'paired_ranking/gift.npy',mmap_mode='r')
    gold=np.load(WORK/'gift_transfer/gift.npz')['rec']
    keys={(int(i),int(g)):k for k,(i,g) in enumerate(gold[0,:,:2])}
    feat=[]
    labels,ids,boxes,values=[],[],[],[]
    for j in range(0,len(ORDER)-PILOT,16):
        with np.load(OUT/f'ablate_{j:04d}.npz') as ab:
            ids_chunk=ab['idx']
            cached=ab['raw'][:,1]
        for off,i in enumerate(ids_chunk):
            d=read(PILOT+j+off)
            assert i==d['idx']
            gt=d['gt']
            if not len(gt):
                continue
            ann=items[i][1][1]
            labels.extend(d['labels'])
            ids.extend([i]*len(gt))
            boxes.extend(ann['bboxes'][gt])
            feat.append(d['coords'])
            pred=np.array([[measure(x,ann,gt) for x in model] for model in (full[i],cached[off])])
            np.testing.assert_allclose(pred[0,:,:,0],gold[:,[keys[i,g] for g in gt],6])
            values.append(pred)
    return np.array(labels),np.array(ids),np.array(boxes),np.concatenate(feat,axis=3),np.concatenate(values,axis=2)


def main():
    labels,ids,boxes,feat,values=collect()
    a=axis()
    pilot=np.concatenate([d['coords'][:,0] for d in map(read,range(PILOT)) if len(d['gt'])],axis=2)
    scale=np.linalg.norm((pilot[:,0]-pilot[:,1]).mean(1),axis=-1)
    fg,bg=(np.einsum('pvrnd,pd->rpvn',feat,a)/scale[None,:,None,None]).mean(1)
    mid,gap=(fg+bg)/2,fg-bg
    _,cluster=np.unique(ids,return_inverse=True)
    size=np.log(boxes[:,2:]-boxes[:,:2]+1)
    with (DEST/'score_link.csv').open('w',newline='') as f:
        w=csv.writer(f)
        w.writerow(['view','metric','control','predictor','response','beta','lo','hi'])
        for v,name in [(1,'low_contrast'),(2,'defocus')]:
            dx=np.column_stack([x[v]-x[0] for x in (mid,gap)])
            dx=dx/dx.std(0)
            for h,metric in enumerate(('correct','any','best_iou')):
                g,r=values[:,:,:,h]
                dg,dr=g[v]-g[0],r[v]-r[0]
                y=100*np.column_stack([dg,dr,dg-dr])
                for control in ('geometry','plus_clean'):
                    X=np.column_stack([dx,np.eye(7)[labels],size,size**2])
                    if control=='plus_clean':
                        X=np.column_stack([X,mid[0],gap[0],g[0],r[0]])
                    beta,se=slope(X,y,cluster)
                    for j,key in enumerate(('mid','gap')):
                        for k,target in enumerate(('full','drop_common','full-drop_common')):
                            b,half=beta[j,k],1.96*se[j,k]
                            w.writerow([name,metric,control,key,target,b,b-half,b+half])
                            if v==2 and control=='plus_clean':
                                print(metric,key,target,np.round([b,b-half,b+half],3))


if __name__=='__main__':
    main()
