"""Compare aligned rank-six subspaces using the exact previous paired resamples."""
import csv
import pickle
from pathlib import Path
import numpy as np
from structure import ORDER, OUT, VIEWS, WORK
from spaces import SPACES
from detection import top300, bootstrap
from continuous import calculate

DEST = OUT/'space'


def read():
    raw = np.empty((len(ORDER),len(SPACES),3,900,11),np.float32)
    errors = []
    for j in range(0,len(ORDER),16):
        with np.load(DEST/f'part_{j:04d}.npz') as f:
            np.testing.assert_array_equal(f['idx'],ORDER[j:j+16])
            np.testing.assert_array_equal(f['modes'],SPACES)
            raw[f['idx']] = f['raw']
            errors.extend(f['errors'])
    assert np.isfinite(raw).all() and len(errors)==189
    errors=np.asarray(errors)
    assert errors[:,:4].max()<.002 and errors[:,4:].max()<1e-5
    print('checked views, max abs error',len(errors),errors.max())
    return raw


def summarize(scores,cont,classes):
    scores['random_mean']=(scores[SPACES[1]]+scores[SPACES[2]])/2
    cont['random_mean']=(cont[SPACES[1]]+cont[SPACES[2]])/2
    pairs=[(key,None) for key in scores]+[('learned',key) for key in ('svd','random_mean',*SPACES[1:],'diag')]+[(key,'diag') for key in ('svd','random_mean')]
    with (DEST/'ap.csv').open('w',newline='') as f:
        w=csv.writer(f)
        w.writerow(['comparison','view','ap50','lo','hi','integral','drop_min','drop_max',*classes])
        for a,b in pairs:
            label=a if b is None else a+'-'+b
            x=scores[a] if b is None else scores[a]-scores[b]
            z=cont[a] if b is None else cont[a]-cont[b]
            def contrasts(u):
                return [*u,u[1]-u[0],u[2]-u[0],u[1:].mean(0)-u[0]]
            for v,y,c in zip((*VIEWS,'low-clean','defocus-clean','mean_shift'),contrasts(x),contrasts(z)):
                m=y.mean(0)
                ci=np.percentile(m[1:],[2.5,97.5])
                drop=(y[:,0].sum()-y[:,0])/6
                w.writerow([label,v,m[0],*ci,c,drop.min(),drop.max(),*y[:,0]])
                if v in (*VIEWS,'mean_shift'):
                    print(label,v,np.round([m[0],*ci,c],3))


def main():
    raw=read()
    with (WORK/'size_gift/gift_clean.pkl').open('rb') as f:
        dump=pickle.load(f)
    items=sorted(zip(dump['paths'],dump['results']),key=lambda t:Path(t[0]).name)
    ids=np.arange(len(ORDER))
    n=len(ids)
    weights=np.ones((1001,n),dtype='int32')
    weights[1:]=np.random.default_rng(891).multinomial(n,[1/n]*n,1000)
    with np.load(OUT/'all.npz') as ref, np.load(WORK/'gift_transfer/gift.npz') as old:
        np.testing.assert_array_equal(ref['ids'],ids)
        np.testing.assert_array_equal(ref['full'],old['ap'])
        assert ref['valid'].all()
        scores={'learned':ref['project'],'full':ref['full']}
    with np.load(OUT/'all_integral.npz') as ref:
        cont={k:ref[t][:,:,0].mean(1) for k,t in [('learned','project'),('full','full')]}
    with np.load(WORK/'gift_transfer/diag.npz') as diag:
        scores['diag']=diag['ap']
        cont['diag']=diag['integral'].mean(1)
    for j,key in enumerate(SPACES):
        pred=raw[:,j]
        scores[key]=np.stack([bootstrap({i:top300(x) for i,x in enumerate(pred[:,t])},items,ids,weights) for t in range(3)])
        calc=calculate(pred,items,ids)
        np.testing.assert_allclose(calc[:,:,0],scores[key][:,:,0],atol=5e-5)
        cont[key]=calc[:,:,1].mean(1)
    np.savez(DEST/'ap.npz',ids=ids,**scores)
    summarize(scores,cont,dump['classes'])


if __name__=='__main__':
    main()
