"""Compress paired source-only gradients into small train-by-test response arrays."""
from pathlib import Path
import numpy as np

OUT = Path(__file__).resolve().parents[2]/'work_dirs/gift_grad'
CACHE = Path('/dev/shm/gift_grad_yanjianhang_v2')
OLD = Path('/dev/shm/gift_grad_yanjianhang_v1')
METHODS = ['clean','average','consensus','equal_norm','unit_views','aug_only',
           'shrink','other_mask','angle_match','other_center','direct_sign']
META = ['fraction','energy_fraction','cos_average','cos_clean_avg','cos_clean_selected',
        'cos_clean_delta','cos_clean_kept','cos_clean_dropped','other_fraction','other_energy']


def norm(x):
    return np.sqrt(np.einsum('...i,...i->...',x,x,dtype=np.float64))


def unit(x):
    n = norm(x)
    if not (n>0).all():
        raise ValueError('Zero direction')
    return x/n[...,None]


def cos(a,b):
    return np.sum(a*b,dtype=np.float64)/(norm(a)*norm(b))


def mask(d):
    return (d>0).all(0)|(d<0).all(0)


def candidates(g,other):
    # g is [view, PEFT coordinate] after averaging a fixed pair of images.
    clean = g[0]
    dif = g[1:]-clean
    update = dif.sum(0)/4
    avg = g.mean(0)
    np.testing.assert_allclose(clean+update,avg,rtol=1e-9,atol=1e-12)
    keep = mask(dif)
    kept = update*keep
    selected = clean+kept
    frac = norm(kept)/norm(update)
    scaled = clean+kept/frac
    # Exploratory checks: retain the same length without masking, transfer a
    # different image pair's mask, or match the angle to clean in the original plane.
    other_keep = mask(other[1:]-other[0])
    other_update = other_keep*update
    other_step = clean+other_update*norm(kept)/norm(other_update)
    a = unit(clean)
    tangent = unit(avg-np.dot(a,avg)*a)
    c = cos(clean,selected)
    angle = c*a+np.sqrt(max(0,1-c*c))*tangent
    np.testing.assert_allclose(cos(angle,clean),c,atol=1e-8)
    # Swapping the reference only for mask construction tests the role of
    # the same clean anchor in all three residuals.
    wrong = update*mask(g[1:]-other[0])
    other_center = clean+wrong*norm(kept)/norm(wrong)
    direct = avg*mask(g)
    result = unit(np.stack([clean,avg,selected,scaled,unit(g).mean(0),g[1:].mean(0),
                            clean+frac*update,other_step,angle,other_center,direct]))
    meta = [keep.mean(),frac**2,cos(avg,selected),cos(clean,avg),c,cos(clean,update),
            cos(clean,kept),cos(clean,update-kept),other_keep.mean(),(norm(other_update)/norm(update))**2]
    assert len(METHODS)==len(result) and len(META)==len(meta)
    return result,meta


def read(folder,idx,name,views):
    with np.load(folder/f'g{idx:03d}.npz') as f:
        assert f['name']==name
        if folder==CACHE:
            np.testing.assert_array_equal(f['views'],views)
        a = f['grad'][:len(views)]
        assert a.shape==(len(views),524352) and np.isfinite(a).all()
        return a


def evaluate(folder,names,support,test,preconditioner):
    # Each set of two pairs shares one exploratory counterfactual. Primary
    # directions only use the two images assigned to that batch.
    vec,meta,shifts = [],[],[]
    for j in range(0,64,4):
        data = np.stack([read(folder,i,names[i],support) for i in range(j,j+4)])
        shifts.append(unit(data[:,1:]-data[:,:1]).astype('float32'))
        batches = data.reshape(2,2,4,-1).mean(1,dtype=np.float64)
        for a,b in [batches,batches[::-1]]:
            directions,desc = candidates(a,b)
            vec.append(directions.astype('float32'))
            meta.append(desc)
    vec = np.stack(vec)
    np.testing.assert_allclose(norm(vec),1,atol=1e-6)
    rows = vec.reshape(-1,vec.shape[-1])
    targets = test.reshape(-1,test.shape[-1])
    def product(x,y):
        # Float64 dot products with bounded memory.
        out = np.zeros((len(x),len(y)))
        for i in range(0,x.shape[1],8192):
            out += x[:,i:i+8192].astype(float)@y[:,i:i+8192].astype(float).T
        return out
    responses = product(rows,targets).reshape(32,len(METHODS),64,len(test[0]))
    np.testing.assert_allclose(responses[0,:,0],vec[0].astype(float)@test[0].astype(float).T,atol=1e-8)
    scaled = unit(rows*preconditioner).astype('float32')
    conditioned = product(scaled,targets).reshape(responses.shape)
    dx = np.vstack(shifts)
    dy = unit(test[:,1:]-test[:,:1]).astype('float32')
    transfer = product(dx.reshape(-1,dx.shape[-1]),dy.reshape(-1,dy.shape[-1])).reshape(64,3,64,5)
    return responses,np.stack(meta),transfer,conditioned


def main():
    with np.load(OUT/'expand.npz') as d:
        support,held,names = d['support'],d['held'],d['names']
        with np.load(OUT/'conditioning.npz') as opt:
            np.testing.assert_array_equal(opt['kind'],d['kind'])
            preconditioner = opt['scale']
    with np.load(OUT/'gram.npz') as z:
        oldnames = z['names']
        np.testing.assert_array_equal(z['views'][:4],['clean','contrast','blur','jpeg'])
        for i in (0,63):
            a = read(OLD,i,oldnames[i],support)
            historical = sum(z[k][5*i:5*i+4,5*i:5*i+4] for k in ['hra_u','alpha','gate','diag_scale','beta'])
            np.testing.assert_allclose(a.astype(float)@a.astype(float).T,historical,rtol=1e-8,atol=1e-8)
    assert len(set(names)|set(oldnames))==256
    test = np.stack([read(CACHE,i,names[i],held) for i in range(64,128)])
    out = dict(norms=norm(test),methods=METHODS,diagnostics=META,support=support,held=held)
    for split,folder,keys in [('new',CACHE,names),('prior',OLD,oldnames)]:
        print('computing',split,flush=True)
        for name,val in zip(['response','meta','shift','conditioned'],evaluate(folder,keys,support,test,preconditioner)):
            assert np.isfinite(val).all()
            out[split+'_'+name] = val
    tmp = OUT/'transfer.tmp.npz'
    np.savez(tmp,**out)
    tmp.replace(OUT/'transfer.npz')
    print('responses saved')


if __name__=='__main__':
    main()
