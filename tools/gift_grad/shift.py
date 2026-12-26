"""Does a perturbation induce a reproducible change across disjoint images?"""
import numpy as np
from report import OUT, N, VIEWS, save, summary, normalize, packed


def main():
    with np.load(OUT/'gram.npz') as z:
        parts = {k:z[k] for k in ('hra_u','alpha','gate','diag_scale','beta')}
    rng = np.random.default_rng(7842)
    train,test = [np.vstack([np.ones(N),rng.multinomial(N,np.full(N,1/N),size=2000)])/N for _ in range(2)]
    rows = []
    ids = np.arange(10*N).reshape(2*N,5).T
    tr,va = ids[:,:N],ids[:,N:]
    for group,raw in [('all',sum(parts.values())),('rotation',parts['hra_u']+parts['alpha']+parts['gate']),
                      ('scaling',parts['diag_scale']+parts['beta']),('vectors',parts['hra_u']+parts['diag_scale']+parts['gate'])]:
        # Difference of unit gradients isolates direction. Raw differences retain loss magnitude.
        for kind,k in [('angle',normalize(raw)),('raw',raw)]:
            def diff(a,b):
                return k[np.ix_(a,b)]-k[np.ix_(a,ids[0])]-k[np.ix_(ids[0],b)]+k[np.ix_(ids[0],ids[0])]
            for s in range(1,5):
                a = ids[s]
                d = diff(a,a)
                norm = np.sqrt(np.diag(d))
                assert norm.min()>1e-10
                for t in range(1,5):
                    b = ids[t]
                    e = diff(a,b)
                    z = np.sqrt(np.diag(diff(b,b)))
                    cross = e[:N,N:]/norm[:N,None]/z[None,N:]
                    val = packed(train@cross,test)
                    # Swap only with the *other* clean seed for the evaluation image.
                    # Across splits all images and seeds are independent.
                    b0 = va[4] if t!=4 else va[0]
                    r = k[np.ix_(tr[s],va[t])]-k[np.ix_(tr[0],va[t])]-k[np.ix_(tr[s],b0)]+k[np.ix_(tr[0],b0)]
                    z2 = np.sqrt(k[va[t],va[t]]+k[b0,b0]-2*k[va[t],b0])
                    alt = packed(train@(r/norm[:N,None]/z2[None,:]),test)
                    rows.append([group,kind,VIEWS[s],VIEWS[t],*summary(val),*summary(alt)])
                    if group=='all' and kind=='angle':
                        print(VIEWS[s],VIEWS[t],np.round(summary(val),5),np.round(summary(alt),5))
    save('shift.csv','group kind support probe cosine lo hi alt alo ahi',rows)


if __name__=='__main__':
    main()
