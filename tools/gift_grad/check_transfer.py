"""Small CPU checks for the transfer estimators without any checkpoints."""
import numpy as np
from transfer import METHODS, candidates, unit, norm
from transfer_report import paired, draws


def main():
    rng = np.random.default_rng(52)
    g,other = rng.normal(size=(2,4,1000))
    res,meta = candidates(g,other)
    m = dict(zip(METHODS,res))
    clean = g[0]
    avg = g.mean(0)
    keep = ((g[1:] > clean).all(0)|(g[1:] < clean).all(0))
    np.testing.assert_allclose(m['average'],unit(avg))
    np.testing.assert_allclose(m['consensus'],unit(np.where(keep,avg,clean)))
    np.testing.assert_allclose(norm(res),1)
    np.testing.assert_allclose(m['angle_match']@m['clean'],m['consensus']@m['clean'])
    np.testing.assert_allclose(meta[0],keep.mean())
    # Swapping two augmentations must not change a direction.
    permuted,_ = candidates(g[[0,3,1,2]],other)
    np.testing.assert_allclose(res,permuted,rtol=1e-8,atol=1e-12)
    # Compare weighted bootstrap to direct replication, both sides independently.
    a,b = draws(5,125),draws(7,278)
    x = rng.normal(size=(5,7,6))
    y = paired(x,a,b)
    for i in (0,1,5,20,2000):
        drawn = np.repeat(np.repeat(x,np.rint(a[i]*5).astype(int),axis=0),np.rint(b[i]*7).astype(int),axis=1)
        np.testing.assert_allclose(y[i],drawn.mean((0,1)),atol=1e-12)
    print('candidate, norm, permutation and paired resampling checks passed')


if __name__=='__main__':
    main()
