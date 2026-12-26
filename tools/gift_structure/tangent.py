"""Read cached GIFT gradients along a fixed path toward an isotropic subspace reflection."""
import csv
from pathlib import Path
import numpy as np
from scipy.linalg import logm, expm
import torch
import torch.nn.functional as F

from structure import WORK, OUT, GIFT, decompose


def product(u):
    r=torch.eye(6,dtype=torch.float64)
    for v in F.normalize(u.reshape(6,6),dim=1):
        r=r-2*v[:,None] @ (v[None] @ r)
    return r.flatten()


def tangent(u):
    # In a fixed orthonormal basis, r(t) = -exp((1-t) log(-r)).
    # Reconstruct its derivative by a minimum-norm change to the six vectors.
    q,m=decompose(u)
    r=m['full'].numpy()+np.eye(6)
    a=logm(-r)
    assert np.isrealobj(a) and np.linalg.norm(a.T+a)<1e-10
    dz=-a @ r
    z=(u.double() @ q).flatten()
    j=torch.autograd.functional.jacobian(product,z).numpy()
    sol,_,rank,_=np.linalg.lstsq(j,dz.ravel(),rcond=1e-10)
    assert rank==15
    np.testing.assert_allclose(j@sol,dz.ravel(),atol=1e-10)
    eps=1e-5
    for t in [eps,-eps]:
        eq=product(z+t*torch.from_numpy(sol)).numpy().reshape(6,6)
        np.testing.assert_allclose(eq,-expm((1-t)*a),atol=1e-9,rtol=0)
    return (sol.reshape(6,6) @ q.T.numpy()).ravel()


def make():
    s=torch.load(GIFT/'weights/gift_detr_dwd.pth',map_location='cpu')['state_dict']
    types=['hra_u','alpha','gate','diag_scale','beta']
    keys=[f'backbone.blocks.{i}.attn.{name}.' for i in range(8,24) for name in ('qkv','proj')]
    assert keys==[k[:-5] for k in s if k.endswith('hra_u')]
    kinds=np.concatenate([np.full(s[p+t].numel(),i) for p in keys for i,t in enumerate(types)])
    np.testing.assert_array_equal(kinds,np.load(WORK/'gift_grad/expand.npz')['kind'])
    # QKV and output projection separately. Also test shrinking each alpha toward zero.
    dirs=np.zeros((4,len(kinds)),dtype=np.float64)
    offset=0
    for i,p in enumerate(keys):
        d=tangent(s[p+'hra_u'])
        dirs[i%2,offset:offset+len(d)]=d
        dirs[2+i%2,offset+len(d)]=-s[p+'alpha'].item()
        offset+=sum(s[p+t].numel() for t in types)
    assert offset==len(kinds)
    np.save(OUT/'tangents.npy',dirs)


def read(version):
    base=Path(f'/dev/shm/gift_grad_yanjianhang_v{version}')
    dirs=np.load(OUT/'tangents.npy')
    meta=np.load(WORK/'gift_grad'/('gram.npz' if version==1 else 'expand.npz'))
    for lo,key in [(0,'support'),(64,'held')]:
        labels=meta['views' if version==1 else key]
        vals=[]
        for i in range(lo,lo+64):
            with np.load(base/f'g{i:03d}.npz') as f:
                assert f['name']==meta['names'][i]
                if version==2:
                    np.testing.assert_array_equal(labels,f['views'])
                g=f['grad']
                assert g.shape==(len(labels),dirs.shape[1]) and np.isfinite(g).all()
                if version==1:
                    a=meta['hra_u'].diagonal()[5*i:5*i+5]
                    np.testing.assert_allclose(np.sum(g[:,np.load(WORK/'gift_grad/expand.npz')['kind']==0].astype(float)**2,axis=1),a,rtol=1e-6)
                vals.append(g@dirs.T)
        x=np.stack(vals)
        np.savez(OUT/f'tangent_{version}_{key}.npz',x=x,labels=labels,names=meta['names'][lo:lo+64])
        yield key,labels,x


def report():
    rng=np.random.default_rng(8907)
    with (OUT/'tangent.csv').open('w',newline='') as f:
        w=csv.writer(f)
        w.writerow(['version','split','view','path','mean','lo','hi','positive','delta_clean','delta_lo','delta_hi'])
        for version in (1,2):
            for key,labels,x in read(version):
                x=np.concatenate([x[:,:,:2],x[:,:,:2].sum(-1,keepdims=True),x[:,:,2:]],axis=2)
                b=rng.multinomial(64,[1/64]*64,4000)/64
                boot=np.einsum('bi,ivj->bvj',b,x)
                for i,v in enumerate(labels):
                    for j,path in enumerate(['qkv','proj','both','shrink_qkv','shrink_proj']):
                        m=x[:,i,j].mean()
                        ci=np.percentile(boot[:,i,j],[2.5,97.5])
                        delta=boot[:,i,j]-boot[:,0,j]
                        w.writerow([version,key,v,path,m,*ci,(x[:,i,j]>0).sum(),m-x[:,0,j].mean(),*np.percentile(delta,[2.5,97.5])])
                    print(version,key,v,x[:,i].mean(0).round(4),flush=True)


if __name__=='__main__':
    import sys
    if '--make' in sys.argv:
        make()
    else:
        report()
