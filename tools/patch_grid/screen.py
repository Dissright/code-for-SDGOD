"""Fast source-only check of how patch alignment relates to paired detector errors."""
import csv
from pathlib import Path

import numpy as np
from PIL import Image

WORK = Path(__file__).resolve().parents[2]/'work_dirs'
OUT = WORK/'patch_grid'
MODELS = ('base','gift')


def split_index(box, grid):
    # Largest rectangle of the box in any cell / largest attainable at fixed size.
    lo, hi = box[:,:2]*grid, box[:,2:]*grid
    mid = np.floor((lo+hi)/2)
    covered = np.minimum(hi,mid+1)-np.maximum(lo,mid)
    return 1-(covered/np.minimum(hi-lo,1)).prod(1)


def iou(a,b):
    inter = np.maximum(0,np.minimum(a[...,2:],b[...,2:])-np.maximum(a[...,:2],b[...,:2])).prod(-1)
    return inter/((a[...,2:]-a[...,:2]).prod(-1)+(b[...,2:]-b[...,:2]).prod(-1)-inter)


def main():
    OUT.mkdir(exist_ok=True)
    with np.load(WORK/'paired_geometry/gift.npz') as g:
        ids,gt,names = g['id'],g['gt'].astype(float),g['images']
    sizes = []
    for name in names:
        with Image.open(WORK/'pseudo_val/clean/VOC2007/JPEGImages'/name) as im:
            sizes.append(im.size)
    img,_,label = ids.T
    shape = np.array(sizes)[img]
    boxes = (gt+[0,0,1,1])/np.tile(shape,2)
    wh = (boxes[:,2:]-boxes[:,:2])*40
    keep = (wh.prod(1)<=9)&(boxes[:,:2]>0).all(1)&(boxes[:,2:]<1).all(1)
    w,h = np.log(wh[keep]).T
    x,y = ((boxes[keep,:2]+boxes[keep,2:])/2).T
    controls = np.column_stack([np.eye(7)[label[keep]],w,h,w*w,w*h,h*h,w**3,h**3,x,y,x*x,x*y,y*y])
    # Controls are diagnostic covariates only. No detector parameters are updated.
    cols, keys = [], []
    for model in MODELS:
        with np.load(WORK/f'paired_geometry/{model}.npz') as geom, np.load(WORK/f'gift_transfer/{model}.npz') as scores:
            for key, value in [('id',ids),('images',names),('gt',gt)]:
                np.testing.assert_array_equal(geom[key],value)
            rec = scores['rec']
            for r in rec:
                np.testing.assert_array_equal(r[:,:3],ids)
            ov = iou(geom['best'].astype(float),gt[:,None,None,:])
            np.testing.assert_allclose(ov[:,:,-1],rec[:,:,3].T,atol=1e-5)
            for name, val in [('score',rec[:,:,6].T),('dense_iou',ov[:,:,0]),('last_iou',ov[:,:,-1])]:
                for j, view in enumerate(['clean','low_contrast-clean','defocus-clean']):
                    cols.append((val[:,j]-(val[:,0] if j else 0))[keep])
                    keys.append((model,name,view))
    outcome = np.column_stack(cols)
    group = img[keep]
    table = []
    for grid in [40,39,41]:
        split = split_index(boxes[keep],grid)
        design = np.column_stack([split,controls])
        inv = np.linalg.pinv(design)
        beta = inv@outcome
        influence = inv[0,:,None]*(outcome-design@beta)
        total = np.zeros((len(names),len(cols)))
        np.add.at(total,group,influence)
        se = np.sqrt((total**2).sum(0))
        # Compare 20% loss of attainable overlap with no loss. Percent units.
        for j,(model,metric,view) in enumerate(keys):
            effect = 20 * beta[0,j]
            radius = 20 * 1.96 * se[j]
            row = dict(grid=grid,model=model,metric=metric,view=view,n=len(group),images=len(np.unique(group)),
                       split20=int((split>=.2).sum()),effect=effect,lo=effect-radius,hi=effect+radius)
            table.append(row)
            if grid==40 or metric=='score' and view=='defocus-clean':
                print(grid,model,metric,view,np.round([row[k] for k in ('effect','lo','hi')],2))
    print('objects, images, split >= .2',*[table[0][k] for k in ('n','images','split20')])
    with (OUT/'screen.csv').open('w',newline='') as f:
        writer = csv.DictWriter(f,fieldnames=table[0].keys())
        writer.writeheader()
        writer.writerows(table)


if __name__=='__main__':
    main()
