"""Match mean squared token response on clean reference images, with no labels or tuning."""
import csv
import pickle
from pathlib import Path
import numpy as np
from structure import WORK, OUT, ORDER, MODES, VIEWS
from spaces import SPACES
from response_report import REF, NAMES

DEST=OUT/'calibrated'


def factors():
    energies=[]
    for j in range(REF):
        with np.load(OUT/f'response/img_{j:04d}.npz') as z:
            assert z['idx']==ORDER[j] and z['views'][0]=='clean'
            np.testing.assert_array_equal(z['names'],NAMES)
            energies.append(z['grid'][0])
    e=np.mean(energies,axis=0,dtype=np.float64)
    f=np.sqrt(e[:,:1]/e)
    assert f.shape==(32,4) and np.isfinite(f).all() and (f>0).all()
    np.testing.assert_allclose(e*f**2,np.broadcast_to(e[:,:1],e.shape))
    return f


def main():
    from detection import top300, bootstrap
    from continuous import calculate
    f=factors()
    with (WORK/'size_gift/gift_clean.pkl').open('rb') as fp:
        dump=pickle.load(fp)
    items=sorted(zip(dump['paths'],dump['results']),key=lambda t:Path(t[0]).name)
    pred,energies,errs=[],[],[]
    for j in range(REF,len(ORDER),16):
        name=f'part_{j:04d}.npz'
        with np.load(OUT/name) as a,np.load(OUT/'space'/name) as b,np.load(DEST/name) as c:
            for data,m in [(a,MODES),(b,SPACES),(c,SPACES)]:
                np.testing.assert_array_equal(data['idx'],ORDER[j:j+16])
                np.testing.assert_array_equal(data['modes'],m)
            np.testing.assert_array_equal(c['factors'],f)
            energies.append(c['energy'])
            errs.extend(c['errors'])
            pred.append(np.concatenate((a['raw'][:,[MODES.index('project')]],b['raw'],c['raw']),axis=1))
    e=np.concatenate(energies)
    assert np.isfinite(e[:,:,1:]).all() and np.isfinite(e[::16,:,0]).all()
    print('checks',len(errs),'max',np.max(errs))
    # Compare propagated energies on exactly the same audited examples as the project path.
    for key,arr in [('sample',e[::16]),('all_controls',e[:,:,1:])]:
        print(key,'actual RMS by view',np.sqrt(arr.sum(-1).mean(0)).round(4))
    np.savez(DEST/'energy.npz',energy=e,ids=ORDER[REF:],factors=f)
    ids=ORDER[REF:]
    predictions=np.concatenate(pred)[np.argsort(ids)]
    ids=np.sort(ids)
    n=len(ids)
    weights=np.ones((1001,n),dtype='int32')
    weights[1:]=np.random.default_rng(891).multinomial(n,[1/n]*n,1000)
    counts=np.stack([np.bincount(items[i][1][1]['labels'],minlength=7) for i in ids])
    weights=weights[(weights@counts>0).all(1)]
    scores,cont={},{}
    for j,key in enumerate(['project',*SPACES,*['matched_'+m for m in SPACES]]):
        raw=predictions[:,j]
        scores[key]=np.stack([bootstrap({i:top300(x) for i,x in zip(ids,raw[:,v])},items,ids,weights) for v in range(3)])
        ap=calculate(raw,items,ids)
        np.testing.assert_allclose(ap[:,:,0],scores[key][:,:,0],atol=5e-5)
        cont[key]=ap[:,:,1].mean(1)
        print(key,scores[key][:,:,0].mean(1).round(3),flush=True)
    for d in (scores,cont):
        for pre in ('','matched_'):
            d[pre+'random_mean']=(d[pre+SPACES[1]]+d[pre+SPACES[2]])/2
    np.savez(DEST/'ap.npz',ids=ids,**scores)
    pairs=[(k,None) for k in scores]
    for k in (*SPACES,'random_mean'):
        pairs.extend([('project',k),('project','matched_'+k),('matched_'+k,k)])
    with (DEST/'ap.csv').open('w',newline='') as fp:
        w=csv.writer(fp)
        w.writerow(['comparison','view','ap50','lo','hi','integral',*dump['classes']])
        for a,b in pairs:
            x=scores[a] if b is None else scores[a]-scores[b]
            y=cont[a] if b is None else cont[a]-cont[b]
            for v,z,c in zip((*VIEWS,'low-clean','defocus-clean'),[*x,x[1]-x[0],x[2]-x[0]],[*y,y[1]-y[0],y[2]-y[0]]):
                m=z.mean(0)
                w.writerow([a if b is None else a+'-'+b,v,m[0],*np.percentile(m[1:],[2.5,97.5]),c,*z[:,0]])


if __name__=='__main__':
    main()
