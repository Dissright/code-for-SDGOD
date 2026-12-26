"""Compare adapters at a shared clean starting point on the regular source views."""
import csv
import numpy as np
from relations import WORK, OUT, ORDER, VIEWS


def main():
    ids = ORDER[128:]
    n = len(ids)
    rec, bg = [], []
    for name in ('off','gift'):
        with np.load(WORK/f'gift_transfer/{name}.npz') as f:
            rec.append(f['rec'])
            bg.append(f['neg'][:,ids])
    rec, bg = np.stack(rec), np.stack(bg)
    for r in rec.reshape(6,-1,8):
        np.testing.assert_array_equal(r[:,:3],rec[0,0,:,:3])
    rec = rec[:,:,np.isin(rec[0,0,:,0],ids)]
    assert rec.shape[2]==5704
    i,_,c = rec[0,0,:,:3].astype(int).T
    j = np.argsort(ORDER)[i]-128
    np.testing.assert_array_equal(ids[j],i)
    w = np.ones((2001,n))
    w[1:] = np.random.default_rng(7341).multinomial(n,np.full(n,1/n),size=2000)
    def sum_pairs(mask, values):
        # Image by image pair counts. Pair sampling excludes copies of the same image.
        pair = np.zeros((n,n))
        np.add.at(pair,j[mask],values[mask])
        np.fill_diagonal(pair,0)
        return ((w@pair)*w).sum(1)
    rows = []
    for t in (1,2):
        def gap(view):
            return rec[:,view,:,6,None]-bg[:,view].transpose(0,2,1)[:,c,:]
        clear = gap(0)
        shared = (clear>0).all(0)
        current = gap(t)
        # Require usable foreground for both branches, both views.
        good = rec[:,[0,t],:,4].astype(bool).all((0,1))
        stable = good & (np.abs(rec[:,t,:,3]-rec[:,0,:,3])<=.05).all(0)
        for name,mask in [('all',np.ones(len(j),bool)), ('eligible',good), ('stable_best_iou',stable),
                          ('noncar',good & (c!=2)),('car',good & (c==2))]:
            for start,use in [('shared',shared),('close',shared & (np.abs(clear[0]-clear[1])<=.05))]:
                count = sum_pairs(mask,use)
                rates = [100*sum_pairs(mask,use*((a<0)+.5*(a==0)))/count for a in current]
                dif = rates[1]-rates[0]
                row = [VIEWS[t],name,start,mask.sum(),int(count[0]),rates[0][0],rates[1][0],dif[0],*np.percentile(dif[1:],[2.5,97.5])]
                rows.append(row)
                print(*row[:5], np.round(row[5:],3),flush=True)
    with (OUT/'rank_gate.csv').open('w',newline='') as f:
        wr = csv.writer(f)
        wr.writerow(['view','group','clean','gt_pool','pairs','off','gift','diff','lo','hi'])
        wr.writerows(rows)


if __name__=='__main__':
    main()
