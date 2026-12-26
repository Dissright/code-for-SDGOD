"""Check for benefits beyond the second forward pass and simple two-view mixing."""
import numpy as np
from report import OUT,N,VIEWS,save,normalize,packed


def main():
    with np.load(OUT/'gram.npz') as z:
        raw = sum(z[k] for k in ('hra_u','alpha','gate','diag_scale','beta'))
    idx = np.arange(10*N).reshape(2*N,5).T
    k = normalize(raw)
    rng = np.random.default_rng(45321)
    results = []
    for n in (2,8,32,64):
        # Random disjoint-image subsets without replacement, matched between methods.
        pick = rng.random((2000,N)).argsort(axis=1)[:,:n]
        tr = np.zeros((len(pick),N))
        np.put_along_axis(tr,pick,1/n,axis=1)
        for group,weights in [('unit',np.ones(10*N)),('raw',np.sqrt(raw.diagonal()))]:
            for source in (1,2,3):
                ids = np.r_[idx[0,:N],idx[source,:N],idx[4,:N]]
                gram = k[np.ix_(ids,ids)]
                a,b,c = np.split(np.tile(tr,(1,3))*weights[ids],3,axis=1)
                zero = np.zeros_like(tr)
                u,v,r = [np.hstack(x) for x in [(a,zero,zero),(zero,b,zero),(zero,zero,c)]]
                def norm(w):
                    return w/np.sqrt(packed(w@gram,w))[:,None]
                methods = dict(clean=norm(u),aug=norm(v),mean=norm(u+v),repeat=norm(u+r))
                for t in range(4):
                    if t==source:
                        continue
                    probe = k[np.ix_(ids,idx[t,N:])].mean(1)
                    if group=='raw':
                        probe = k[np.ix_(ids,idx[t,N:])]@weights[idx[t,N:]]/N
                    y = {name:w@probe for name,w in methods.items()}
                    for left,right in [('mean','repeat'),('mean','clean'),('aug','mean')]:
                        delta = y[left]-y[right]
                        results.append([n,group,VIEWS[source],VIEWS[t],left+'-'+right,delta.mean(),
                                        np.mean(delta>0),*np.percentile(delta,[5,95])])
    save('control.csv','batch scale support probe comparison average win_fraction p05 p95',results)


if __name__=='__main__':
    main()
