"""Check class-specific agreement after removing true class and global confidence."""
import argparse
import csv
import numpy as np
from relations import OUT, REF, STAGES, VIEWS, unit


def agreement(x,y,label,image,weights,remove_car):
    # Remove true label, optionally car as well. Zero-sum directions discard
    # common shifts and lengths. Exact zero changes contribute zero.
    keep = label[:,None]!=np.arange(7)
    if remove_car:
        keep[:,2] = False
    def direction(z):
        center = (keep*z).sum(1,keepdims=True)/keep.sum(1,keepdims=True)
        return unit((z-center)*keep)
    x,y = direction(x),direction(y)
    paired,other,total = np.zeros((3,len(weights)))
    for c in np.unique(label):
        use = label==c
        a,b,im = x[use],y[use],image[use]
        group,g = np.unique(im,return_inverse=True)
        w = weights[:,group]
        # Subtract all same-image pairings from the product of weighted sums.
        # Each class uses its own mean over other-image pairs.
        sums = np.zeros((len(group),16))
        np.add.at(sums,g,np.column_stack([a,b,(a*b).sum(1),np.ones(len(g))]))
        result = w@sums
        count = result[:,-1]
        between = (result[:,:7]*result[:,7:14]).sum(1)-(w*w)@(sums[:,:7]*sums[:,7:14]).sum(1)
        denom = count**2-(w*w)@(sums[:,-1]**2)
        usable = denom>0
        paired += result[:,14]*usable
        other += count*between/np.where(usable,denom,1)*usable
        total += count*usable
    return paired/total,other/total,total[0]


def run(end):
    with np.load(OUT/f'rivals_{end}.npz') as data:
        rows,scores,similarities = (data[k] for k in ['rows','scores','similarities'])
    j,_,_,label = rows.T
    n = end-REF
    weights = np.vstack([np.ones(n),np.random.default_rng(632).multinomial(n,np.full(n,1/n),size=1000)])
    p = np.clip(scores,1e-7,1-1e-7)
    logits = np.log(p/(1-p))
    with (OUT/f'rival_test_{end}.csv').open('w',newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['stage','view','pick','omit','sample','n','paired','other_image','gap','lo','hi'])
        for s,sim in enumerate(similarities,1):
            for v in range(2):
                x = sim[3+v]-sim[5+v]
                for k,pick in enumerate(['score','iou']):
                    y = logits[k,0,v]-logits[k,2,v]
                    ok = np.isfinite(y).all(1)
                    for name,use in [('all',ok),('later',ok&(j>=432)),('noncar',ok&(label!=2))]:
                        if use.sum()<100:
                            continue
                        for omit in [False,True]:
                            a,b,num = agreement(x[use],y[use],label[use],j[use]-REF,weights,omit)
                            d = a-b
                            line = [STAGES[s],VIEWS[v+1],pick,'gt_car' if omit else 'gt',name,int(num),
                                    a[0],b[0],d[0],*np.percentile(d[1:],[2.5,97.5])]
                            writer.writerow(line)
                            if s==3 and name=='all':
                                print(*line[:6],np.round(line[6:],4))


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--end',type=int,default=996)
    run(p.parse_args().end)
