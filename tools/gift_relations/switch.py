"""Rival agreement in regular forward passes with adapters disabled or enabled."""
import csv
import pickle
from pathlib import Path
import sys
import numpy as np
from relations import OUT, REF, STAGES, VIEWS, WORK, load, unit
from rivals import agreement
sys.path.insert(0,str(WORK/'paired_ranking'))
from measure import iou


def read_scores(rows):
    with (WORK/'size_gift/gift_clean.pkl').open('rb') as f:
        dump = pickle.load(f)
    items = sorted(zip(dump['paths'],dump['results']),key=lambda x:Path(x[0]).name)
    by_image = {i:np.flatnonzero(rows[:,1]==i) for i in np.unique(rows[:,1])}
    ref = np.load(WORK/'paired_ranking/gift.npy',mmap_mode='r')
    scores = np.full((2,3,len(rows),7),np.nan)
    for path in sorted((WORK/'gift_transfer').glob('part_*.npz')):
        with np.load(path) as f:
            ids,raw = f['idx'],f['raw']
        for i,x in zip(ids,raw):
            if i not in by_image:
                continue
            ann = items[i][1][1]
            for m,views in enumerate([x[0],ref[i]]):
                for v,a in enumerate(views):
                    ov = iou(a[:,:4],ann['bboxes'])
                    peak = a[:,4:].max(1)
                    for k in by_image[i]:
                        g,c = rows[k,2:]
                        same = np.flatnonzero(ann['labels']==c)
                        valid = (same[ov[:,same].argmax(1)]==g)&(ov[:,g]>=.5)
                        if valid.any():
                            scores[m,v,k] = a[np.where(valid,peak,-1).argmax(),4:]
    return scores


def main():
    rows,_,z = load(996)
    n = np.count_nonzero(rows[:,0]<REF)
    rows = rows[n:]
    with np.load(OUT/'metrics_996.npz') as f:
        np.testing.assert_array_equal(f['rows'],rows)
        ids = f['idx']
    p = np.clip(read_scores(rows),1e-7,1-1e-7)
    with np.load(OUT/'rivals_996.npz') as f:
        np.testing.assert_allclose(p[1,1:],np.clip(f['scores'][0,3],1e-7,1-1e-7))
    scores = np.log(p/(1-p))
    j,_,_,label = rows.T
    count = 996-REF
    weights = np.vstack([np.ones(count),np.random.default_rng(632).multinomial(count,np.full(count,1/count),size=1000)])
    with (OUT/'switch.csv').open('w',newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['stage','view','mode','omit','sample','n','paired','other_image','gap','lo','hi'])
        for s,stage in enumerate(STAGES):
            a = unit(z[:3,:,s,0].astype('float32'))
            sim = a[:,:,n:]@a[0,:,:n].transpose(0,2,1)
            classes = sim[:,:,np.arange(len(rows))[:,None,None],ids].mean(-1)
            for v in (1,2):
                x = classes[v]-classes[0]
                y = scores[:,v]-scores[:,0]
                valid = np.isfinite(y).all((0,2))
                for sample,ok in [('all',valid),('noncar',valid&(label!=2))]:
                    for omit in (False,True):
                        for key,u,b in [('off',x[0],y[0]),('gift',x[1],y[1]),('interaction',x[1]-x[0],y[1]-y[0])]:
                            paired,other,total = agreement(u[ok],b[ok],label[ok],j[ok]-REF,weights,omit)
                            d = paired-other
                            line = [stage,VIEWS[v],key,'gt_car' if omit else 'gt',sample,int(total),
                                    paired[0],other[0],d[0],*np.percentile(d[1:],[2.5,97.5])]
                            writer.writerow(line)
                            if s==3 and sample=='all' and not omit:
                                print(*line[:6],np.round(line[6:],4))


if __name__=='__main__':
    main()
