"""Sensitivity of the fixed-path score gain to removing each matched FP category."""
import csv
import pickle
from pathlib import Path
import numpy as np
from fixed_report import DEST, WORK, PAIRS, NAMES, VIEWS, ORDER, load, terms, top300
from ap_stats import lib
from errors import label_detections, groups, overlap


def evaluate(raw, anns, weights):
    buckets = [[] for _ in range(7)]
    for j,(pred,ann) in enumerate(zip(raw,anns)):
        d = top300(pred)
        by_class = [d[d[:,5]==k,:5] for k in range(7)]
        for c,score,tag,gt in label_detections(ann,by_class):
            # Keep ignored regions out of the strict background set, even if
            # they do not qualify for VOC's same-class ignored match.
            near_ignore = overlap(by_class[c][:,:4],ann['bboxes_ignore']).max(1,initial=0)>=.1
            tag[(tag==5)&near_ignore] = 7
            buckets[c].append((score,tag,gt,np.full(len(tag),j,'int32')))
    out = np.empty((7,7,len(weights)))
    for c,records in enumerate(buckets):
        scores,tags,gt,img = zip(*records)
        scores, tags, img = map(np.concatenate,(scores,tags,img))
        for k,remove in enumerate((None,1,2,3,4,5,7)):
            # Match the main evaluator's ordering of equal scores after removal.
            sel = np.flatnonzero(tags!=remove) if remove is not None else np.arange(len(tags))
            order = sel[np.argsort(-scores[sel])]
            t,ids = tags[order],img[order]
            keep = t!=6
            tp = (t[keep]==0).astype('uint8')
            lib.voc_ap(ids[keep],tp,len(tp),weights,np.array(gt,'int32'),len(gt),len(weights),out[k,c])
    return out


def main():
    ids,base,cross = load(len(ORDER))
    with (WORK/'size_gift/gift_clean.pkl').open('rb') as fp:
        dump = pickle.load(fp)
    items = sorted(zip(dump['paths'],dump['results']),key=lambda t:Path(t[0]).name)
    anns = [items[i][1][1] for i in ids]
    w = np.ones((1001,len(ids)),'int32')
    w[1:] = np.random.default_rng(891).multinomial(len(ids),[1/len(ids)]*len(ids),1000)
    counts = w@np.stack([np.bincount(a['labels'],minlength=7) for a in anns])
    w = w[(counts>0).all(1)]
    rows = []
    with np.load(DEST/'stats.npz') as check:
        for v in [2,0,1]:
            data = {}
            for r,m in [(i,i) for i in range(4)]+PAIRS:
                raw = base[:,r,v].copy()
                if r!=m:
                    raw[:,:,4:] = cross[:,v,PAIRS.index((r,m))]
                data[r,m] = evaluate(raw,anns,w)
                np.testing.assert_allclose(data[r,m][0],check[f'p{r}{m}'][v,0],atol=1e-8)
                np.testing.assert_allclose(data[r,m][5],check[f'p{r}{m}'][v,6],atol=1e-8)
            scores = {NAMES[k]:terms(data,k)['score'] for k in range(1,4)}
            scores['random_mean'] = (scores[NAMES[2]]+scores[NAMES[3]])/2
            for control,x in scores.items():
                for k,label in enumerate([*groups[1:6],'near_ignore'],1):
                    diff = x[0]-x[k]
                    avg = diff.mean(0)
                    row = [VIEWS[v],control,label,x[0,:,0].mean(),x[k,:,0].mean(),avg[0],*np.percentile(avg[1:],[2.5,97.5]),*diff[:,0]]
                    rows.append(row)
                    if control in ('random_mean','svd'):
                        print(*row[:3],np.round(row[3:8],3),flush=True)
    with (DEST/'errors.csv').open('w',newline='') as fp:
        writer = csv.writer(fp)
        writer.writerow(['view','control','removed','score','remaining','difference','lo','hi',*dump['classes']])
        writer.writerows(rows)


if __name__ == '__main__':
    main()
