"""Exact two-term attribution of the true-class sigmoid score at a selected box."""
import csv
import numpy as np
from relations import OUT, VIEWS


def sigmoid(x):
    return 1/(1+np.exp(-x))


def components(p,y,kind):
    logit = np.log(p/(1-p))
    actual = logit[np.arange(len(y)),y]
    if kind=='mean':
        common = logit.mean(1)
    else:
        logit[np.arange(len(y)),y] = -np.inf
        common = logit.max(1)
    return common,actual-common


def main():
    data = dict(np.load(OUT/'rivals_996.npz'))
    j,_,_,labels = data['rows'].T
    n = 996-432
    w0 = np.vstack([np.ones(n),np.random.default_rng(903).multinomial(n,np.full(n,1/n),size=1000)])
    with (OUT/'decomposition.csv').open('w',newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['pick','view','mode','group','reference','term','n','change','lo','hi'])
        for k,pick in enumerate(('score','iou')):
            for v in range(2):
                p = data['scores'][k,:,v]
                for key,idx in [('generic-aligned',0),('generic-gift',3)]:
                    valid = np.isfinite(p[[idx,2]]).all((0,2))&(j>=432)
                    for group,ok in [('all',valid),('noncar',valid&(labels!=2))]:
                        a,b = p[idx,ok],p[2,ok]
                        y = labels[ok]
                        assert a.min()>0 and b.min()>0 and a.max()<1 and b.max()<1
                        w = w0[:,j[ok]-432]
                        w /= w.sum(1,keepdims=True)
                        for kind in ('mean','rival'):
                            c0,d0 = components(a,y,kind)
                            c1,d1 = components(b,y,kind)
                            total = (b-a)[np.arange(len(y)),y]
                            c = .5*(sigmoid(c1+d0)-sigmoid(c0+d0)+sigmoid(c1+d1)-sigmoid(c0+d1))
                            d = .5*(sigmoid(c0+d1)-sigmoid(c0+d0)+sigmoid(c1+d1)-sigmoid(c1+d0))
                            np.testing.assert_allclose(c+d,total,atol=1e-10)
                            terms = 100*(w@np.column_stack([total,c,d]))
                            for t,col in enumerate(['total','reference','relative']):
                                writer.writerow([pick,VIEWS[v+1],key,group,kind,col,len(y),terms[0,t],*np.percentile(terms[1:,t],[2.5,97.5])])
                            if group=='all' and v==1:
                                print(pick,key,kind,len(y),np.round(terms[0],3),np.round(np.percentile(terms[1:],[2.5,97.5],axis=0).T,3).tolist())


if __name__=='__main__':
    main()
