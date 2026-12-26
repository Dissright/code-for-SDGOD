"""Evaluate decoder input swaps with standard seven-class, 11-point VOC AP50, and verify stage replay."""
import csv
import pickle
import sys
from collections import defaultdict

import numpy as np
from analyze import out,STAGES,VIEWS,params,iou,save_csv

root=out.parents[1]
sys.path.insert(0,str(root/'work_dirs/query_stages'))
from errors import label_detections,ap
sys.path.insert(0,str(root/'work_dirs/paired_ranking'))
from restore_scores import per_class


def main():
    with (root/'work_dirs/size_gift/gift_clean.pkl').open('rb') as f:
        dump=pickle.load(f)
    items=sorted(zip(dump['paths'],dump['results']),key=lambda row:row[0].split('/')[-1])
    prior=set(np.random.default_rng(20261129).choice(len(items),256,replace=False))
    rows=[]
    for model in ('base','gift'):
        d=dict(np.load(out/f'{model}.npz'))
        lookup={(d['images'][i],g):k for k,(i,g,_) in enumerate(d['id'])}
        pred=iou(params(d['best'].astype(float)),params(d['gt'].astype(float))[:,None,None,:])
        errors=[]
        with (root/f'work_dirs/query_stages/{model}_objects.csv').open() as f:
            for r in csv.DictReader(f):
                if r['domain'] in VIEWS:
                    vals=[float(r[k]) for k in ('A','B',*STAGES[2:])]
                    errors.append(np.abs(pred[lookup[r['image'],int(r['gt'])],VIEWS.index(r['domain'])]-vals))
        assert len(errors)==5187 and np.max(errors)<.0001
        print(model,'max original stage IoU difference',np.max(errors))
        native=np.load(root/f'work_dirs/paired_ranking/{model}.npy',mmap_mode='r')
        hybrid=np.load(out/f'{model}_hybrids.npy',mmap_mode='r')
        assert native.shape[:1]==hybrid.shape[:1]==(len(items),)
        stats=defaultdict(lambda:[[],[],0])
        for i,(p,(_,ann,_)) in enumerate(items):
            assert p.split('/')[-1]==d['images'][i]
            split='repeat256' if i in prior else 'main740'
            samples={}
            for vi,view in enumerate(VIEWS):
                q=native[i,vi]
                samples[view]=per_class(q,q[:,4:])
            for j,key in enumerate(('clean_refs','clean_memory')):
                q=hybrid[i,j]
                samples[key]=[q[q[:,5]==c,:5] for c in range(7)]
            for condition,dets in samples.items():
                for c,s,t,n in label_detections(ann,dets):
                    row=stats[split,condition,c]
                    row[0].append(s);row[1].append(t);row[2]+=n
        for (split,condition,c),(scores,types,n) in stats.items():
            t=np.concatenate(types)[np.argsort(-np.concatenate(scores))]
            rows.append(dict(model=model,split=split,condition=condition,cls=dump['classes'][c],
                             n=n,ap50=ap(t[t!=6]==0,n)))
    save_csv('ap50.csv',rows)
    with (root/'work_dirs/paired_ranking/score_restore_ap.csv').open() as f:
        prior_ap={(r['model'],r['view'],r['category']):float(r['ap']) for r in csv.DictReader(f)
                  if r['method']=='original'}
    diff=[abs(r['ap50']-prior_ap[r['model'],r['condition'],r['cls']]) for r in rows
          if r['split']=='main740' and r['condition'] in ('low_contrast','defocus')]
    print('prior same-set class AP max difference',max(diff))
    assert max(diff)<.001


if __name__=='__main__':
    main()
