"""Does opposing frozen drift predict better detection in ordinary GIFT passes?"""
import csv
import numpy as np
from relations import WORK, OUT, ORDER, VIEWS, STAGES, load, unit
from report import outcomes, fit


def hard_rank(rows, scores):
    # Fixed bank of other images, scores from the corresponding model and view.
    ranks = np.zeros_like(scores)
    for m, name in enumerate(['off','gift']):
        neg = np.load(WORK/f'gift_transfer/{name}.npz')['neg']
        for t in range(3):
            for c in range(7):
                sel = rows[:,3]==c
                fg = scores[m,t,sel,None]
                bg = neg[t,ORDER[128:],c]
                wins = (fg>bg)+.5*(fg==bg)
                wins[np.arange(len(fg)), rows[sel,0]-128] = 0
                ranks[m,t,sel] = wins.sum(1)/(len(bg)-1)
    return ranks


def regress(j, x, y, within):
    if within:
        _, idx, count = np.unique(j, return_inverse=True, return_counts=True)
        keep = count[idx]>1
        def center(a):
            sums = np.zeros((len(count),a.shape[1]))
            np.add.at(sums,idx,a)
            return (a-(sums/count[:,None])[idx])[keep]
        j,x,y = j[keep],center(x),center(y)
        # Drop one class column and any class absent from multi-object images.
        cols = []
        for i in range(x.shape[1]):
            if np.linalg.matrix_rank(x[:,cols+[i]],tol=1e-8)>len(cols):
                cols.append(i)
        assert cols[0]==0
        x = x[:,cols]
    b,se = fit(x,y,j)
    return len(j),b,se


def main():
    rows, boxes, z = load(996)
    sel = rows[:,0]>=128
    j,_,_,c = rows[sel].T
    size = np.log(boxes[sel,2:]-boxes[sel,:2]+1.)
    data = outcomes(rows[sel])
    data['rank'] = hard_rank(rows[sel],data['score'])
    summary, links = [], []
    np.testing.assert_array_equal(z[:,0,0],z[:,1,0])
    for t in (1,2):
        # Double difference: positive if adapters improve change from clean.
        change = np.column_stack([100*((v[1,t]-v[1,0])-(v[0,t]-v[0,0])) for v in data.values()])
        controls = np.column_stack([np.eye(7)[c],size,size**2,data['score'][:,0].T,data['iou'][:,0].T,
                                    data['score'][0,t],data['iou'][0,t]])
        for s in range(1,6):
            for norm in ['raw','unit']:
                a = z[[0,t],:,s,0][:,:,sel].astype(float)
                if norm=='unit':
                    a = unit(a)
                off,gift = a[1]-a[0]
                delta = gift-off
                u,v,f = [np.linalg.norm(x,axis=1) for x in (off,delta,gift)]
                assert min(u.min(),v.min(),f.min())>0
                oppose = -np.einsum('ij,ij->i',off,delta)/(u*v)
                shrink = np.log(u/f)
                np.testing.assert_allclose(f*f,u*u+v*v-2*u*v*oppose,rtol=1e-7)
                summary.append([VIEWS[t],STAGES[s],norm,len(j),oppose.mean(),100*(oppose>0).mean(),
                                100*(shrink>0).mean(),np.median(f/u)])
                for key,q in [('opposition',oppose),('log_shrink',shrink)]:
                    x = np.column_stack([(q-q.mean())/q.std(),controls,np.log(u)])
                    if key=='opposition':
                        x = np.column_stack([x,np.log(v)])
                    for within in [False,True]:
                        n,b,se = regress(j,x,change,within)
                        for out,val,h in zip(data,b,1.96*se):
                            links.append([VIEWS[t],STAGES[s],norm,key,'within' if within else 'adjusted',
                                          out,n,val,val-h,val+h])
                        if s==3 and within:
                            print(*summary[-1][:4],key,np.round(summary[-1][4:],3),np.round(b,3),flush=True)
    for name,header,values in [('compensation',['view','stage','norm','n','mean_opposition','opposed_pct','shrank_pct','median_ratio'],summary),
                               ('compensation_link',['view','stage','norm','predictor','control','outcome','n','beta','lo','hi'],links)]:
        with (OUT/f'{name}.csv').open('w',newline='') as f:
            w = csv.writer(f)
            w.writerow(header)
            w.writerows(values)


if __name__=='__main__':
    main()
