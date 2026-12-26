"""Source-only diagnostic: restore one matched class score per stable GT, then recompute actual top-300 VOC AP."""
import csv
import pickle
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from measure import iou

out=Path(__file__).resolve().parent
root=out.parents[1]
sys.path.insert(0,str(root/'work_dirs/query_stages'))
from errors import label_detections,ap


def per_class(raw,scores):
    flat=scores.ravel()
    idx=np.argpartition(flat,-300)[-300:]
    idx=idx[np.argsort(-flat[idx],kind='stable')]
    return [np.column_stack((raw[idx[idx%7==cls]//7,:4],flat[idx[idx%7==cls]])) for cls in range(7)]


def main():
    models=('base','gift')
    data={m:dict(np.load(out/f'{m}_scores.npz')) for m in models}
    raw={m:np.load(out/f'{m}.npy',mmap_mode='r') for m in models}
    gt=data['gift']['gt']
    with (root/'work_dirs/size_gift/gift_clean.pkl').open('rb') as f:
        dump=pickle.load(f)
    items=sorted(zip(dump['paths'],dump['results']),key=lambda row:Path(row[0]).name)
    chosen=np.ones(len(items),bool)
    chosen[np.random.default_rng(20261129).choice(len(items),256,replace=False)]=False
    tables=defaultdict(lambda:[[],[],0])
    for vi,view in enumerate(('low_contrast','defocus'),1):
        stable=chosen[gt[:,0].astype(int)].copy()
        for m in models:
            ious=data[m]['fg'][:,[0,vi],1]
            stable &= np.isfinite(ious).all(1)&(np.abs(ious[:,0]-ious[:,1])<=.05)
        for m in models:
            for i in np.flatnonzero(chosen):
                ann=items[i][1][1]
                pred=raw[m][i,vi]
                orig=pred[:,4:]
                updated=orig.copy()
                overlaps=iou(pred[:,:4],ann['bboxes'])
                for k in np.flatnonzero(stable & (gt[:,0]==i)):
                    g,cls=gt[k,1:3].astype(int)
                    same=np.flatnonzero(ann['labels']==cls)
                    valid=(same[overlaps[:,same].argmax(1)]==g)&(overlaps[:,g]>=.5)
                    ids=np.flatnonzero(valid)
                    q=ids[np.argmax(orig[ids,cls])]
                    assert orig[q,cls]==data[m]['fg'][k,vi,0]
                    updated[q,cls]=data[m]['fg'][k,0,0]
                for method,s in [('original',orig),('restore_clean',updated)]:
                    for c,sc,t,n in label_detections(ann,per_class(pred,s)):
                        r=tables[m,view,method,c]
                        r[0].append(sc);r[1].append(t);r[2]+=n
    rows=[]
    for (m,v,method,c),(s,t,n) in tables.items():
        order=np.argsort(-np.concatenate(s))
        t=np.concatenate(t)[order]
        rows.append(dict(model=m,view=v,method=method,category=dump['classes'][c],gt=n,ap=ap(t[t!=6]==0,n)))
    with (out/'score_restore_ap.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)

if __name__=='__main__':
    main()
