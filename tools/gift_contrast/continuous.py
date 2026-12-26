"""Sensitivity check for discrete VOC thresholds and rare categories."""
import argparse
import csv
import pickle
from pathlib import Path

import numpy as np
from axes import ORDER, PILOT, OUT, WORK
from detection import top300
from errors import label_detections, ap

DEST=OUT/'controls'
VIEWS=('clean','low_contrast','defocus')


def calculate(raw, items, ids):
    result=[]
    for view in range(3):
        buckets=[[] for _ in range(7)]
        for i,x in zip(ids,raw[:,view]):
            det=top300(x)
            ann=items[i][1][1]
            for c,s,t,ng in label_detections(ann,[det[det[:,5]==k,:5] for k in range(7)]):
                buckets[c].append((s,t,ng))
        values=[]
        for bucket in buckets:
            scores,tags,gt=zip(*bucket)
            t=np.concatenate(tags)[np.argsort(-np.concatenate(scores))]
            tp=t[t!=6]==0
            precision=tp.cumsum()/np.arange(1,len(tp)+1)
            env=np.maximum.accumulate(precision[::-1])[::-1]
            values.append([ap(tp,sum(gt)),env[tp].sum()*100/sum(gt)])
        result.append(values)
    return np.array(result)


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--seeds',type=int,choices=[1,2,3],default=3)
    count=p.parse_args().seeds
    with (WORK/'size_gift/gift_clean.pkl').open('rb') as f:
        dump=pickle.load(f)
    items=sorted(zip(dump['paths'],dump['results']),key=lambda r:Path(r[0]).name)
    ids=ORDER[PILOT:]
    sort=np.argsort(ids)
    names=np.load(DEST/'design.npz')['names'].tolist()
    values={}
    for k in range(count+1):
        keys=names[2*k-1:2*k+1] if k else ['common']
        prefix=DEST/('seed'+keys[0].split('_')[1]) if k else OUT/'ablate'
        parts=[]
        for j in range(0,len(ids),16):
            with np.load(f'{prefix}_{j:04d}.npz') as f:
                np.testing.assert_array_equal(f['idx'],ids[j:j+16])
                parts.append(f['raw'])
        raw=np.concatenate(parts)[sort]
        for a,key in enumerate(keys):
            z=calculate(raw[:,a if k else 1],items,ids[sort])
            ref=np.load(DEST/f'stats_868_{key}.npz')['values'][:,0,:,0]
            np.testing.assert_allclose(z[:,:,0],ref,atol=5e-5)
            values[key]=z
    for kind in ('matched','uniform'):
        values[kind]=np.mean([v for key,v in values.items() if key.startswith(kind+'_')],0)
    with (DEST/f'continuous_{count}.csv').open('w',newline='') as f:
        w=csv.writer(f)
        w.writerow(['control','view','metric','common_minus_control','leave_one_min','leave_one_max',*dump['classes']])
        for key,score in values.items():
            if key=='common':
                continue
            diff=values['common']-score
            for v,view in enumerate(VIEWS+('defocus-clean',)):
                for m,metric in enumerate(('VOC11','continuous')):
                    x=diff[v,:,m] if v<3 else diff[2,:,m]-diff[0,:,m]
                    loo=(x.sum()-x)/6
                    w.writerow([key,view,metric,x.mean(),loo.min(),loo.max(),*x])
                    if key in ('matched','uniform'):
                        print(key,view,metric,np.round([x.mean(),loo.min(),loo.max()],3))


if __name__=='__main__':
    main()
