"""Label-free logit recombinations at the same 00 query and coordinates."""
import csv
import numpy as np
from scipy.special import logit, expit, logsumexp
from output_swap import load_data, IDS, VIEWS, OUT, stats, bootstrap, top300


def main():
    items, classes, raw, w = load_data()
    with (OUT/'output_parts.csv').open() as f:
        check = {(r['view'],r['scores']):float(r['value']) for r in csv.DictReader(f)
                 if r['class']=='macro' and r['term']=='total'}
    rows = []
    for t,view in enumerate(VIEWS[1:3]):
        base = raw[:,t,0]
        def measure(prob):
            mix = base.copy()
            mix[:,:,4:] = prob
            y = bootstrap({i:top300(x) for i,x in zip(IDS,mix)},items,IDS,w)
            return np.vstack([y,y.mean(0)])
        before = measure(base[:,:,4:])
        for mode,index in [('B',6),('A',5)]:
            new = raw[:,t,index,:,4:]
            a,b = [logit(x.astype(float)) for x in (base[:,:,4:],new)]
            assert np.isfinite(a+b).all()
            after = measure(new)
            np.testing.assert_allclose((after-before)[-1,0],check[view,mode])
            for key,fn in [('mean',np.mean),('logsumexp',logsumexp),('max',np.max)]:
                # In each convention, moving a query's scalar preserves all pairwise logit gaps.
                shift = fn(b,axis=2,keepdims=True)-fn(a,axis=2,keepdims=True)
                common = measure(expit(a+shift))
                relative = measure(expit(b-shift))
                scalar = ((common-before)+(after-relative))/2
                vector = ((relative-before)+(after-common))/2
                np.testing.assert_allclose(scalar+vector,after-before,atol=1e-9)
                for name,data in [('scalar_only',common-before),('relative_only',relative-before),
                                  ('scalar',scalar),('relative',vector),('total',after-before)]:
                    for c,vals in zip(classes+['macro'],data):
                        rows.append([view,mode,key,name,c,*stats(vals)])
                    if view=='defocus' and name!='total':
                        print(view,mode,key,name,np.round(stats(data[-1]),3),flush=True)
    with (OUT/'output_logits.csv').open('w',newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['view','scores','center','term','class','value','lo','hi'])
        writer.writerows(rows)


if __name__=='__main__':
    main()
