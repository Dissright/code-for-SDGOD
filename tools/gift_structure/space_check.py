"""Repeat paired subspace comparisons using continuous interpolated AP50."""
import csv
import pickle
from pathlib import Path

import numpy as np

from integral import check, measure
from space_report import DEST, read
from spaces import SPACES
from structure import WORK, OUT, ORDER, VIEWS


def main():
    check()
    raw = read()
    with (WORK/'size_gift/gift_clean.pkl').open('rb') as f:
        dump = pickle.load(f)
    items = sorted(zip(dump['paths'],dump['results']),key=lambda t:Path(t[0]).name)
    anns = [r[1][1] for r in items]
    n = len(ORDER)
    weights = np.ones((1001,n),'int32')
    weights[1:] = np.random.default_rng(891).multinomial(n,[1/n]*n,1000)
    with np.load(OUT/'all_integral.npz') as f:
        np.testing.assert_array_equal(f['ids'], np.arange(n))
        scores = {'learned':f['project']}
    for j,name in enumerate(SPACES):
        scores[name] = np.stack([measure(raw[:,j,v],anns,weights) for v in range(3)])
    scores['random_mean'] = (scores[SPACES[1]]+scores[SPACES[2]])/2
    with (DEST/'ap.csv').open() as f:
        ref = {(r['comparison'],r['view']):float(r['integral']) for r in csv.DictReader(f)}
    with (DEST/'integral.csv').open('w',newline='') as f:
        w = csv.writer(f)
        w.writerow(['comparison','view','ap50','lo','hi','drop_min','drop_max',*dump['classes']])
        for name in (*SPACES,'random_mean'):
            key = 'learned-'+name
            d = scores['learned']-scores[name]
            for v,x in zip((*VIEWS,'low-clean','defocus-clean','mean_shift'),[*d,d[1]-d[0],d[2]-d[0],d[1:].mean(0)-d[0]]):
                y = x.mean(0)
                np.testing.assert_allclose(y[0],ref[key,v],atol=1e-6)
                ci = np.percentile(y[1:],[2.5,97.5])
                drop = (x[:,0].sum()-x[:,0])/6
                w.writerow([key,v,y[0],*ci,drop.min(),drop.max(),*x[:,0]])
                if name in ('svd','random_mean'):
                    print(key,v,np.round([y[0],*ci,drop.min(),drop.max()],3))


if __name__=='__main__':
    main()
