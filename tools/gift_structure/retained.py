"""Compare the learned-subspace interventions with disabling rotation entirely."""
import csv
import numpy as np
from structure import WORK, OUT, VIEWS, MODES


def main():
    with np.load(OUT/'all.npz') as f:
        np.testing.assert_array_equal(f['ids'],np.arange(996))
        assert f['valid'].all()
        scores={k:f[k] for k in ('full',)+MODES}
    with np.load(WORK/'gift_transfer/gift.npz') as old:
        np.testing.assert_array_equal(old['ap'],scores['full'])
    with np.load(WORK/'gift_transfer/diag.npz') as old:
        base=old['ap']
    with (OUT/'retained.csv').open('w',newline='') as f:
        w=csv.writer(f)
        w.writerow(['mode','view','ap50_gain_over_scale','lo','hi','positive_classes'])
        for name,a in scores.items():
            for v,d in zip(VIEWS,a-base):
                y=d.mean(0)
                vals=[y[0],*np.percentile(y[1:],[2.5,97.5]),int((d[:,0]>0).sum())]
                w.writerow([name,v,*vals])
                print(name,v,np.round(vals,3))


if __name__=='__main__':
    main()
