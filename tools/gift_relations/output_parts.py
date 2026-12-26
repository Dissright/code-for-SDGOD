"""Score-only diagnostic with fixed 00 boxes. No GT used by the model."""
import csv
import numpy as np
from output_swap import load_data, IDS, VIEWS, OUT, stats, bootstrap, top300
from errors import overlap


def partition(boxes, ann):
    gt = np.concatenate([ann['bboxes'], ann['bboxes_ignore']])
    classes = np.concatenate([ann['labels'], ann['labels_ignore']])
    ov = overlap(boxes, gt)
    # Per (query, class), before Top-300. Includes potential duplicates.
    part = np.full((len(boxes), 7), 4, np.uint8)
    part[ov.max(1, initial=0) < .1] = 2
    for c in np.unique(classes):
        same = np.flatnonzero(classes == c)
        k = same[ov[:, same].argmax(1)]
        ok = (k < len(ann['labels'])) & (ov[np.arange(len(boxes)), k] >= .5)
        part[ok, c] = 1
    return part


def main():
    items, classes, raw, w = load_data()
    with (OUT/'output_swap.csv').open() as f:
        check = {(r['view'], r['pair'], r['class']): float(r['value']) for r in csv.DictReader(f)
                 if r['term']=='ap' and r['ref']=='0'}
    rows = []
    for t, view in enumerate(VIEWS[1:3]):
        base = raw[:, t, 0]
        parts = np.stack([partition(x[:, :4],items[i][1][1]) for i,x in zip(IDS,base)])
        for mode, index in [('A',5),('B',6)]:
            table = []
            for mask in range(8):
                values = base.copy()
                values[:,:,4:] = np.where((parts & mask) != 0, raw[:,t,index,:,4:], base[:,:,4:])
                boxes = {i:top300(x) for i,x in zip(IDS,values)}
                y = bootstrap(boxes,items,IDS,w)
                if mask in (0,7):
                    code = mode+'0' if mask else '00'
                    np.testing.assert_allclose(y[:,0], [check[view,code,c] for c in classes])
                table.append(np.vstack([y,y.mean(0)]))
            terms = {f'ap_{m}':v for m,v in enumerate(table)}
            total = table[7]-table[0]
            terms['total'] = total
            contributions = []
            for bit,name in [(1,'eligible'),(2,'background'),(4,'other')]:
                change = sum((table[m|bit]-table[m])/(6 if m in (1,2,4) else 3)
                             for m in range(8) if not m&bit)
                terms[name] = change
                contributions.append(change)
            np.testing.assert_allclose(sum(contributions), total, atol=1e-9)
            for key, data in terms.items():
                for c, values in zip(classes+['macro'], data):
                    rows.append([view,mode,key,c,*stats(values)])
                if not key.startswith('ap_'):
                    print(view,mode,key,np.round(stats(data[-1]),3),flush=True)
    with (OUT/'output_parts.csv').open('w',newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['view','scores','term','class','value','lo','hi'])
        writer.writerows(rows)


if __name__=='__main__':
    main()
