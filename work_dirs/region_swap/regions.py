"""Choose equal-budget regions on the native 40 by 40 output grid."""
import pickle
from pathlib import Path

import numpy as np
from PIL import Image

out=Path(__file__).resolve().parent
root=out.parents[1]
columns,rows=np.meshgrid(np.arange(40),np.arange(40))
cells=np.column_stack((columns.ravel(),rows.ravel()))
centers=cells+.5

def samples():
    with (root/'work_dirs/size_gift/gift_clean.pkl').open('rb') as f:
        dump=pickle.load(f)
    return sorted(zip(dump['paths'],dump['results']),key=lambda r:Path(r[0]).name)

def membership(boxes):
    lengths=np.maximum(0,np.minimum(cells[:,None]+1,boxes[None,:,2:])-
                       np.maximum(cells[:,None],boxes[None,:,:2]))
    return lengths.prod(2)

def main():
    rg=np.random.default_rng(1201)
    index=[];masks=[]
    for i,(path,(_,ann,_)) in enumerate(samples()):
        with Image.open(root/path) as im:
            w,h=im.size
        scale=np.array([40/w,40/h]*2)
        boxes=ann['bboxes']*scale
        size=np.sqrt((ann['bboxes'][:,2:]-ann['bboxes'][:,:2]+1).prod(1))
        cover=membership(boxes)
        ignored=membership(ann['bboxes_ignore']*scale).sum(1)
        schemes=[[],[]]
        for g in range(len(boxes)):
            box=boxes[g]
            d=np.linalg.norm(np.maximum(np.maximum(box[:2]-centers,centers-box[2:]),0),axis=1)
            own=cover[:,g]
            others=np.delete(cover,g,axis=1).sum(1)+ignored
            clear=others<.01
            interior=np.flatnonzero((own>=.999)&clear)
            edge=np.flatnonzero((own>=.1)&(own<=.9)&clear)
            nearby=np.flatnonzero((own<.01)&(d<=1.5)&clear)
            far=np.flatnonzero((own<.01)&(d>=5)&clear)
            # The remote control is background; near/remote thresholds use distance to the GT rectangle.
            if len(far)>=8:
                if min(len(interior),len(edge),len(nearby))>=3:
                    schemes[0].append((g,interior,edge,nearby,far))
                if 32<=size[g]<48 and ann['labels'][g]==2:
                    local=np.flatnonzero((d<=1.5)&clear)
                    if len(local)>=3:
                        # Include the highest-overlap cells, then their immediate neighbours.
                        order=np.lexsort((local,d[local],-own[local]))
                        schemes[1].append((g,local[order],far))
        for scheme,opts in enumerate(schemes):
            if not opts:
                continue
            g,*regions=opts[rg.integers(len(opts))]
            n=min(8,*(len(a) for a in regions)) if scheme==0 else min(6,len(regions[0]))
            target=np.full((4,8),-1,dtype='int32')
            for j,available in enumerate(regions):
                chosen=rg.choice(available,n,replace=False) if scheme==0 or j==1 else available[:n]
                target[j,:n]=chosen
            index.append((i,g,scheme,int(ann['labels'][g]),size[g],n))
            masks.append(target)
    np.savez_compressed(out/'regions.npz',index=np.array(index),masks=np.stack(masks))
    ids=np.array(index)
    for k in range(2):
        r=ids[ids[:,2]==k]
        print('scheme',k,'n',len(r),'q10/50/90 size',np.percentile(r[:,4],[10,50,90]),
              'median tokens',np.median(r[:,5]),'classes',np.bincount(r[:,3].astype(int),minlength=7))

if __name__=='__main__':
    main()
