"""Paired image resampling and direction reproducibility summaries."""
import csv
import itertools
from collections import defaultdict
from pathlib import Path

import numpy as np

OUT=Path(__file__).resolve().parent


def main():
    with (OUT/'metrics.csv').open() as f:
        metrics=list(csv.DictReader(f))
    with (OUT/'image_iou.csv').open() as f:
        boxes=list(csv.DictReader(f))
    rows=[]
    specs=[(m,'original') for m in dict.fromkeys(r['condition'] for r in metrics) if m!='original']
    specs.extend((f'projected_{r}',f'balanced_{r}') for r in ('0.05','0.2'))
    lookup={(r['domain'],r['condition'],int(r['shard'])):r for r in metrics}
    domains=list(dict.fromkeys(r['domain'] for r in metrics))
    summarize=defaultdict(list)
    for r in boxes:
        key=r['domain'],r['subset'],r['condition']
        summarize[key].append(r)
    for domain,sub in itertools.product(domains,('all','small','32–96')):
        org=summarize[domain,sub,'original']
        images=sorted({int(r['image']) for r in org})
        index={n:i for i,n in enumerate(images)}
        counts=np.array([next(int(r['n']) for r in org if int(r['image'])==n) for n in images])
        by_mode={}
        for a,b in specs:
            for mode in (a,b):
                if mode in by_mode:
                    continue
                vals=np.zeros((4,len(images)))
                for row in summarize[domain,sub,mode]:
                    vals[int(row['shard']),index[int(row['image'])]]=float(row['value_iou'])
                by_mode[mode]=vals
        rng=np.random.default_rng(901)
        w=rng.multinomial(len(images),np.full(len(images),1/len(images)),size=1200)
        s=rng.multinomial(4,np.full(4,1/4),size=len(w))/4
        for a,b in specs:
            v=by_mode[a]-by_mode[b]
            shard=v.sum(1)/counts.sum()
            by_image=(w@v.T)/(w@counts)[:,None]
            lo,hi=np.percentile((by_image*s).sum(1),[2.5,97.5])
            row=dict(domain=domain,subset=sub,update=a,reference=b,gt=int(counts.sum()),images=len(images),
                     delta_iou=shard.mean(),lo=lo,hi=hi,
                     **{f'iou_shard{i}':el for i,el in enumerate(shard)})
            if sub=='all':
                for k in ('recall75','recall50','rank_risk_pp','correct_topclass','ap50'):
                    vals=np.array([float(lookup[domain,a,i][k])-float(lookup[domain,b,i][k]) for i in range(4)])
                    row[k]=vals.mean()
                    row[k+'_min']=vals.min()
                    row[k+'_max']=vals.max()
            rows.append(row)
    all_keys=list(dict.fromkeys(k for row in rows for k in row))
    with (OUT/'paired_effects.csv').open('w',newline='') as f:
        ww=csv.DictWriter(f,fieldnames=all_keys);ww.writeheader();ww.writerows(rows)


if __name__=='__main__':
    main()
