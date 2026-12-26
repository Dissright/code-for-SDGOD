"""Cross-domain point estimates, reproduce parameters and check native prediction replay."""
import csv
import pickle
from collections import defaultdict

import numpy as np

from analyze_probe import OUT, ROOT, DOMAINS, items, write


def main():
    cases=items()
    images=[(domain,str(path)) for domain,path,_ in cases]
    assert len(images)==len(set(images))
    assert [p for d,p in images if d=='clean']==[p for d,p in images if d=='defocus']
    source=[x for i in range(4) for x in (OUT/f'train_{i}.txt').read_text().splitlines()]
    assert len(set(source))==32 and not set(source)&{p.split('/')[-1] for d,p in images}
    d=np.load(OUT/'gift_0.npz')
    pre={}
    for split in ('clean','fdn','ns'):
        with (ROOT/f'work_dirs/size_gift/gift_{split}.pkl').open('rb') as file:
            data=pickle.load(file)
        for path,(_,ann,det) in zip(data['paths'],data['results']):
            pre[str(path)]=det
    errs=[]
    for i,(domain,path) in enumerate(images):
        if domain=='defocus':
            continue
        orig=pre[path]
        pred=d['detections'][0,i]
        for c,ref in enumerate(orig):
            box=pred[pred[:,5]==c,:5]
            common=min(len(ref),len(box))
            if common:
                order_a=np.argsort(-box[:,4])
                order_b=np.argsort(-ref[:,4])
                errs.extend(abs(box[order_a[:common],4]-ref[order_b[:common],4]))
    assert len(errs)>90000
    print('Replayed detections median/p95 confidence difference',np.percentile(errs,[50,95]))
    with (OUT/'metrics.csv').open() as f:
        values=list(csv.DictReader(f))
    stats=defaultdict(list)
    for r in values:
        stats[r['condition'],int(r['shard'])].append(r)
    row_fields=('mean_iou','recall75','rank_risk_pp','correct_topclass','ap50')
    tables=[]
    for (condition,shard), rs in stats.items():
        references={r['domain']:r for r in stats['original',shard]}
        deltas={r['domain']:np.array([float(r[k])-float(references[r['domain']][k]) for k in row_fields]) for r in rs}
        for part,hs in [('source',['clean']),('source_defocus',['defocus']),('four_domains',DOMAINS[2:])]:
            a=np.mean([deltas[d] for d in hs],axis=0)
            tables.append(dict(condition=condition,shard=shard,scope=part,
                               **dict(zip(row_fields,a))))
    write(tables,'transfer.csv')


if __name__=='__main__':
    main()
