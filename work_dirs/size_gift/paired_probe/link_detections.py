"""Relate the paired feature margin at block 23 to final coverage and proposal coverage."""
from collections import defaultdict
import csv
from pathlib import Path

import numpy as np

root = Path(__file__).resolve().parent
features = {}
with (root/'margins.csv').open() as f:
    for row in csv.DictReader(f):
        if row['layer'] == '23':
            features[row['image'],row['pair'],row['view']] = row
with (root/'paired_detections.csv').open() as f:
    detections = {(r['image'],r['pair'],r['view']):r for r in csv.DictReader(f)}
assert features.keys() == detections.keys()
groups = defaultdict(list)
for (image,pair,view), feat in features.items():
    clean = detections[image,pair,'clean']
    pred = detections[image,pair,view]
    if float(clean['correct_iou']) < .5:
        continue
    size = float(feat['size'])
    for name in ('all', '32-48' if size < 48 else '48-96' if size < 96 else '96+'):
        groups[name,view].append((image, float(pred['proposal_iou']) >= .5,
                                  float(pred['final_iou']) >= .5, float(pred['correct_iou']) >= .5,
                                  float(pred['correct_score']), float(feat['gift'])))
out = []
for (name,view), entries in sorted(groups.items()):
    a = np.array([r[1:] for r in entries])
    hit = a[:,2].astype(bool)
    row = dict(size=name,view=view,n=len(entries),images=len({r[0] for r in entries}),
               encoder_coverage=a[:,0].mean(),any_final_coverage=a[:,1].mean(),
               correct_final_coverage=hit.mean(),correct_score_if_covered=np.median(a[hit,3]),
               margin_if_covered=a[hit,4].mean(),
               margin_if_missed=a[~hit,4].mean() if np.any(~hit) else '')
    out.append(row)
    print(name,view,len(entries),*[round(row[k],3) for k in ('encoder_coverage','any_final_coverage','correct_final_coverage','correct_score_if_covered')])
with (root/'detection_summary.csv').open('w',newline='') as stream:
    w=csv.DictWriter(stream,fieldnames=out[0])
    w.writeheader()
    w.writerows(out)
