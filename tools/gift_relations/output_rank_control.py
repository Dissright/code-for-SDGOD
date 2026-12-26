"""Classwise rank matching and finer score partitions on fixed 00 boxes."""
import csv
from math import comb
import numpy as np
from output_swap import load_data, IDS, VIEWS, OUT, stats, bootstrap, top300
from output_parts import partition, overlap


def rank_match(base, candidate):
    # Same empirical score distribution per class across all images. Ties receive
    # the same middle rank. Top-300 membership may still change across classes.
    result = np.empty_like(base)
    for c in range(7):
        src = candidate[:,:,c].ravel()
        ordered = np.argsort(src, kind='stable')
        x = src[ordered]
        edges = np.r_[0, np.flatnonzero(x[1:]!=x[:-1])+1, len(x)]
        target = np.sort(base[:,:,c], axis=None)
        mapped = np.empty_like(src)
        mapped[ordered] = np.repeat(target[(edges[:-1]+edges[1:]-1)//2], np.diff(edges))
        assert np.all(np.diff(mapped[ordered]) >= 0)
        result[:,:,c] = mapped.reshape(base.shape[:2])
    return result


def split(boxes, ann):
    part = partition(boxes, ann)
    ov = overlap(boxes, ann['bboxes'])
    for c in range(7):
        own = ov[:,ann['labels']==c].max(1,initial=0)
        other = ov[:,ann['labels']!=c].max(1,initial=0)
        # Separate a well localized prediction on a different valid class.
        part[(part[:,c]==4) & (other>=.5) & (own<.5),c] = 8
    return part


def main():
    items, classes, raw, w = load_data()
    with (OUT/'output_parts.csv').open() as f:
        check = {(r['view'],r['scores'],r['term']):float(r['value']) for r in csv.DictReader(f) if r['class']=='macro'}
    rows = []
    for t,view in enumerate(VIEWS[1:3]):
        base = raw[:,t,0]
        part = np.stack([split(x[:,:4],items[i][1][1]) for x,i in zip(base,IDS)])
        for mode,index in [('B',6),('A',5)]:
            for scale in ['raw','matched']:
                if scale=='raw' and (view=='low_contrast' or mode=='A'):
                    continue
                src = raw[:,t,index,:,4:]
                if scale=='matched':
                    src = rank_match(base[:,:,4:],src)
                # Sixteen subsets, every order equally weighted.
                table = []
                for mask in range(16):
                    mix = base.copy()
                    mix[:,:,4:] = np.where((part&mask)!=0,src,base[:,:,4:])
                    boxes = {i:top300(x) for i,x in zip(IDS,mix)}
                    y = bootstrap(boxes,items,IDS,w)
                    table.append(np.vstack([y,y.mean(0)]))
                total = table[15]-table[0]
                if scale=='raw':
                    np.testing.assert_allclose(total[-1,0],check[view,mode,'total'])
                terms = {}
                for bit,name in [(1,'eligible'),(2,'background'),(4,'residual'),(8,'wrong_class')]:
                    terms[name] = sum((table[m|bit]-table[m])/(4*comb(3,bin(m).count('1')))
                                      for m in range(16) if not m&bit)
                np.testing.assert_allclose(sum(terms.values()),total,atol=1e-9)
                terms['total'] = total
                terms['eligible_only'] = table[1]-table[0]
                for key,data in terms.items():
                    for c,vals in zip(classes+['macro'],data):
                        rows.append([view,mode,scale,key,c,*stats(vals)])
                    print(view,mode,scale,key,np.round(stats(data[-1]),3),flush=True)
                with (OUT/'output_rank_control.csv').open('w',newline='') as f:
                    writer = csv.writer(f)
                    writer.writerow(['view','scores','scale','term','class','value','lo','hi'])
                    writer.writerows(rows)


if __name__=='__main__':
    main()
