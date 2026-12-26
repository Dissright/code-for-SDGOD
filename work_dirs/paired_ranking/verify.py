"""Verify raw detections against the prior 256-image run before interpreting scores."""
import csv
import pickle
from pathlib import Path

import numpy as np
from measure import iou,VIEWS

out=Path(__file__).resolve().parent
root=out.parents[1]
with (root/'work_dirs/size_gift/gift_clean.pkl').open('rb') as f:
    dump=pickle.load(f)
items=sorted(zip(dump['paths'],dump['results']),key=lambda row:Path(row[0]).name)
for m in ('base','gift'):
    arr=np.load(out/f'{m}.npy',mmap_mode='r')
    path=root/f'work_dirs/query_stages/{m}_objects.csv'
    with path.open() as f:
        previous={(r['image'],r['domain'],int(r['gt'])):r for r in csv.DictReader(f) if r['domain'] in VIEWS}
    changes=[]
    for i,(p,(_,ann,_)) in enumerate(items):
        name=Path(p).name
        if (name,'clean',0) not in previous:
            continue
        for v,view in enumerate(VIEWS):
            pred=arr[i,v]
            overlaps=iou(pred[:,:4],ann['bboxes'])
            for g,cls in enumerate(ann['labels']):
                prev=previous[name,view,g]
                ids=overlaps[:,g]>=.5
                score=pred[ids,4+cls].max(initial=-1)
                changes.append([abs(score-float(prev['true_score'])),
                                abs(overlaps[:,g].max()-float(prev['L6']))])
    assert len(changes)==len(previous)
    print(m, len(changes), 'rows; |delta| percentiles score / IoU',np.quantile(changes,[.5,.99,1],axis=0))
