"""Describe existing real-domain stage traces using equal class and size criteria."""
import csv
from collections import defaultdict
from pathlib import Path

import numpy as np

out=Path(__file__).resolve().parent
records=[]
for model in ('gift','base'):
    by=defaultdict(list)
    with (out.parent/f'query_stages/{model}_objects.csv').open() as file:
        for row in csv.DictReader(file):
            if row['domain'] in ('low_contrast','defocus') or row['label']!='2':
                continue
            size=float(row['size'])
            group='32-48' if size<48 else '48-96' if size<96 else '96+'
            by[row['domain'],group].append(row)
    for (domain,group),rs in by.items():
        vals=np.array([[float(r[k]) for k in ('A','B','L1','L2','L3','L4','L5','L6')] for r in rs])
        records.append(dict(model=model,domain=domain,size=group,n=len(rs),images=len({r['image'] for r in rs}),
                            **dict(zip(('dense','top900','L1','L2','L3','L4','L5','L6'),vals.mean(0)))))
with (out/'real_domains.csv').open('w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=records[0]);w.writeheader();w.writerows(records)
for row in records:
    if row['model']=='gift' and row['size']=='32-48':
        print(row['domain'],row['n'],round(row['dense'],3),round(row['top900'],3),round(row['L6'],3))
