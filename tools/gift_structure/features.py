"""Fixed-input differences measured from historical GIFT pooled outputs."""
import csv
import numpy as np
from structure import ORDER, OUT, MODES, VIEWS
from axes import read


def load_maps():
    checks=[]
    reference=None
    for path in sorted(OUT.glob('part_*.npz')):
        with np.load(path) as f:
            np.testing.assert_array_equal(f['modes'],MODES)
            if reference is None:
                reference=f['maps']
            np.testing.assert_allclose(reference,f['maps'],atol=1e-6)
            checks.extend(f['checks'])
    assert len(checks) and np.max(checks)<1e-4, checks
    print('checked views, max relative errors',len(checks),np.max(checks,axis=0))
    return reference


def main():
    maps=load_maps()
    cov=np.zeros((3,4,32,6,6))
    count=0
    for data in map(read,range(len(ORDER))):
        count+=len(data['gt'])
        if not len(data['gt']):
            continue
        np.testing.assert_array_equal(data['views'][:3],VIEWS)
        fg,bg=data['coords'][:,:3].astype(float).transpose(2,1,0,3,4)
        for i,x in enumerate([fg,bg,fg-bg,(fg-bg)-(fg-bg)[:1]]):
            cov[:,i]+=x.swapaxes(-1,-2)@x
    print('instances',count)
    diff=maps-np.eye(6)
    energy=np.trace(cov,axis1=-2,axis2=-1)
    error=np.einsum('lmij,vkljh,lmih->vklm',diff,cov,diff,optimize=True)
    np.testing.assert_allclose(error[...,2],4*error[...,0],atol=1e-8)
    np.savez(OUT/'feature_cov.npz',cov=cov,energy=energy,error=error,maps=maps,count=count)
    with (OUT/'features.csv').open('w',newline='') as f:
        w=csv.writer(f)
        w.writerow(['view','quantity','layer','energy','skew_pct','project_pct','reverse_pct','skew_layer_avg_pct'])
        for i,v in enumerate(VIEWS):
            for j,kind in enumerate(('fg','bg','contrast','contrast_shift')):
                if j==3 and i==0:
                    continue
                for group,sl in [('qkv',slice(0,None,2)),('proj',slice(1,None,2)),('all',slice(None))]:
                    e=energy[i,j,sl]
                    d=error[i,j,sl]
                    w.writerow([v,kind,group,e.sum(),*list(100*d.sum(0)/e.sum()),100*np.mean(d[:,0]/e)])
                    if group=='all':
                        print(v,kind,np.round(100*d.sum(0)/e.sum(),3))


if __name__=='__main__':
    main()
