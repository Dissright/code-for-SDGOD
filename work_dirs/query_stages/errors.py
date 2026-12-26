"""VOC07 AP after deleting one group of already-matched false positives."""
import csv
import pickle
from collections import defaultdict
from pathlib import Path

import numpy as np

out = Path(__file__).resolve().parent
root = out.parents[1]
groups = ['tp','duplicate','wrong_class','localization','class_and_location','background','ignored']


def overlap(a,b):
    wh = np.maximum(0,np.minimum(a[:,None,2:4],b[None,:,2:4]) -
                    np.maximum(a[:,None,:2],b[None,:,:2])+1)
    inter = wh.prod(2)
    area1 = (a[:,2:4]-a[:,:2]+1).prod(1)
    area2 = (b[:,2:4]-b[:,:2]+1).prod(1)
    return inter/np.maximum(area1[:,None]+area2[None,:]-inter,1e-9)


def label_detections(ann,dets):
    boxes = np.concatenate((ann['bboxes'],ann['bboxes_ignore']))
    labels = np.concatenate((ann['labels'],ann['labels_ignore']))
    n = len(ann['labels'])
    all_iou = overlap(np.concatenate(dets),boxes)
    start=0
    for cls,det in enumerate(dets):
        iou=all_iou[start:start+len(det)]
        start+=len(det)
        same=np.flatnonzero(labels==cls)
        same_valid=np.flatnonzero(ann['labels']==cls)
        other=np.flatnonzero(ann['labels']!=cls)
        a=iou[:,same_valid].max(1,initial=0)
        b=iou[:,other].max(1,initial=0)
        typ=np.full(len(det),5,np.uint8)
        typ[b>=.1]=4
        typ[(a>=.1)&(a>=b)]=3
        typ[b>=.5]=2
        if len(same):
            best=same[iou[:,same].argmax(1)]
            matches=iou[np.arange(len(det)),best]>=.5
            typ[matches & (best>=n)]=6
            # VOC retains the highest-scoring match to each valid GT.
            eligible=matches & (best<n)
            typ[eligible]=1
            ordered=np.argsort(-det[:,-1])
            ordered=ordered[eligible[ordered]]
            _, first=np.unique(best[ordered],return_index=True)
            typ[ordered[first]]=0
        yield cls,det[:,-1],typ,len(same_valid)


def ap(tp,ngt):
    total=tp.cumsum()
    precision=total/np.arange(1,len(tp)+1)
    envelope=np.maximum.accumulate(precision[::-1])[::-1]
    recalls=total.astype(np.float32)/ngt
    cuts=np.searchsorted(recalls,np.arange(0,1.01,.1).astype(recalls.dtype))
    return np.append(envelope,0)[cuts].mean()*100


def main():
    rows=[]
    for model,folder in [('base','size_12ep'),('gift','size_gift')]:
        for split in ('clean','fdn','ns'):
            with (root/f'work_dirs/{folder}/{model}_{split}.pkl').open('rb') as f:
                d=pickle.load(f)
            records=defaultdict(lambda: [[],[],0])
            for path,(_,ann,dets) in zip(d['paths'],d['results']):
                dom=Path(path).parents[2].name
                for cls,s,t,n in label_detections(ann,dets):
                    r=records[dom,cls]
                    r[0].append(s)
                    r[1].append(t)
                    r[2]+=n
            for (dom,cls),(scores,types,ngt) in records.items():
                score=np.concatenate(scores)
                t=np.concatenate(types)[np.argsort(-score)]
                t=t[t!=6]
                row=dict(model=model,domain=dom,category=d['classes'][cls],gt=ngt,
                         unmatched_gt=ngt-int((t==0).sum()),ap=ap(t==0,ngt))
                for j in range(1,6):
                    row[groups[j]+'_count']=int((t==j).sum())
                    row[groups[j]+'_gain']=ap(t[t!=j]==0,ngt)-row['ap']
                rows.append(row)
            print(model,split,'complete',flush=True)
    with (out/'fp_oracle.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)

if __name__=='__main__':
    main()
