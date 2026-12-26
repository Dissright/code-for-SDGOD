"""Small independent checks for the retrieval and other-image control computations."""
import numpy as np
from rivals import agreement
from relations import unit, metrics, within


def main():
    rng = np.random.default_rng(78)
    x,y = rng.normal(size=(2,16,7))
    labels = np.arange(16)%2
    im = np.arange(16)//3
    weights = np.array([[1,1,1,1,1,1],[0,2,1,2,1,0]],float)
    for omit in (False,True):
        a,b,_ = agreement(x,y,labels,im,weights,omit)
        for k,w in enumerate(weights):
            idx = np.repeat(np.arange(len(x)),w[im].astype(int))
            match,control = [],[]
            for c in (0,1):
                i = idx[labels[idx]==c]
                keep = np.arange(7)!=c
                if omit:
                    keep[2] = False
                def center(z):
                    t = z[i][:,keep]
                    return unit(t-t.mean(1,keepdims=True))
                sim = center(x)@center(y).T
                match.extend(np.diag(sim))
                control.extend([sim[im[i,None]!=im[i][None,:]].mean()]*len(i))
            np.testing.assert_allclose([a[k],b[k]],[np.mean(match),np.mean(control)])
    n = 50
    v = np.repeat(unit(rng.normal(size=(1,62,20))),4,axis=0)
    ids = np.stack([rng.permutation(n)[:35].reshape(7,5) for _ in range(12)])
    labels = np.arange(12)%3
    peers = within(np.column_stack([np.zeros((12,3)),labels]))
    d = metrics(v,n,labels,ids,peers)
    for name in ('neighbors','id_top1','scene_top1','self_cos'):
        np.testing.assert_allclose(d[name],1)
    for k,c in enumerate(labels):
        a = v[0,k+n]@v[0,ids[k]].transpose(0,2,1)
        rivals = np.delete(a,c,axis=0)
        np.testing.assert_allclose(d['class_margin'][:,k],a[c].mean()-rivals.mean(1).max())
        np.testing.assert_allclose(d['auc'][:,k],(a[c,:,None]>rivals.reshape(-1)).mean())
    print('Identity, class rankings and cross-image control checks passed.')


if __name__=='__main__':
    main()
