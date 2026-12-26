"""Bootstrap source-versus-target localization changes with identical update draws."""
import csv
from collections import defaultdict

import numpy as np

from analyze_probe import OUT, DOMAINS, write


def main():
    grouped=defaultdict(list)
    with (OUT/'image_iou.csv').open() as f:
        for r in csv.DictReader(f):
            grouped[r['subset'],r['domain'],r['condition']].append(r)
    steps=list(dict.fromkeys(r[2] for r in grouped if r[2]!='original'))
    rng=np.random.default_rng(4281)
    draws=rng.multinomial(4,np.full(4,.25),size=1600)/4
    rows=[]
    for subset in ('all','small','32–96'):
        boot={}
        point={}
        for domain in DOMAINS:
            native=grouped[subset,domain,'original']
            counts={int(r['image']):int(r['n']) for r in native}
            imgs=list(counts)
            idx={i:k for k,i in enumerate(imgs)}
            n=np.array(list(counts.values()))
            # Source and defocus share image coordinates up to a constant offset.
            view_rng=np.random.default_rng(311 if domain in ('clean','defocus') else rng.integers(2**32))
            w=view_rng.multinomial(len(imgs),np.full(len(imgs),1/len(imgs)),size=len(draws))
            for mode in (*steps,'original'):
                d=np.zeros((4,len(imgs)))
                for r in grouped[subset,domain,mode]:
                    d[int(r['shard']),idx[int(r['image'])]]=float(r['value_iou'])
                point[mode,domain]=d.sum(1)/n.sum()
                boot[mode,domain]=((w@d.T)/(w@n)[:,None]*draws).sum(1)
        for step in steps:
            ref='balanced_'+step.split('_')[1] if step.startswith('projected') else 'original'
            # Include projection vs original as well as the projection vs balanced contrast.
            for comparator in dict.fromkeys((ref,'original')):
                v={d:point[step,d]-point[comparator,d] for d in DOMAINS}
                b={d:boot[step,d]-boot[comparator,d] for d in DOMAINS}
                for view in ('defocus','target_mean','target_minus_source'):
                    if view=='defocus':
                        x,y=v['defocus']-v['clean'], b['defocus']-b['clean']
                    else:
                        x,y=np.mean([v[d] for d in DOMAINS[2:]],0),np.mean([b[d] for d in DOMAINS[2:]],0)
                        if view=='target_minus_source':
                            x=x-v['clean']
                            y=y-b['clean']
                    lo,hi=np.percentile(y,[2.5,97.5])
                    rows.append(dict(subset=subset,update=step,reference=comparator,condition=view,
                                     mean=x.mean(),lo=lo,hi=hi,
                                     **{f'shard{i}':e for i,e in enumerate(x)}))
    write(rows,'generalization_gap.csv')


if __name__=='__main__':
    main()
