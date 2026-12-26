"""Compute object-weighted means and image-cluster bootstrap intervals."""
import csv
from collections import defaultdict
from pathlib import Path

import numpy as np

root = Path(__file__).resolve().parent
with (root / 'margins.csv').open() as stream:
    rows = list(csv.DictReader(stream))
clean = {(r['image'], r['pair'], r['layer']): float(r['gift']) - float(r['adapter_off'])
         for r in rows if r['view'] == 'clean'}
groups = defaultdict(lambda: defaultdict(list))
for r in rows:
    off, on, size = (float(r[name]) for name in ('adapter_off','gift','size'))
    subsets = ['all', '32-48' if size < 48 else '48-96' if size < 96 else '96+']
    if r['class'] == 'car':
        subsets.append('car')
    clean_gain = clean[r['image'], r['pair'], r['layer']]
    for subset in subsets:
        groups[subset,r['layer'],r['view']][r['image']].append(
            [off,on,on-off,on-off-clean_gain])
result = []
for (subset,layer,view), images in sorted(groups.items()):
    counts = np.array([len(v) for v in images.values()])
    sums = np.array([np.sum(v,axis=0) for v in images.values()])
    n = len(counts)
    weights = np.random.default_rng(617).multinomial(n,np.full(n,1/n),size=2000)
    reps = (weights @ sums)/(weights @ counts)[:,None]
    row = dict(subset=subset,layer=layer,view=view,n_images=n,n_objects=counts.sum())
    for i,name in enumerate(('adapter_off','gift','adapter_gain','interaction')):
        row[name] = sums[:,i].sum()/counts.sum()
        row[name+'_lo'], row[name+'_hi'] = np.quantile(reps[:,i],[.025,.975])
    result.append(row)
    if subset=='all' or (layer=='23' and view!='clean'):
        print(subset,layer,view,n,counts.sum(),*[round(row[k],4) for k in (
            'adapter_off','gift','adapter_gain','interaction','interaction_lo','interaction_hi')])
with (root/'margin_summary.csv').open('w',newline='') as stream:
    writer = csv.DictWriter(stream,fieldnames=result[0])
    writer.writeheader()
    writer.writerows(result)
