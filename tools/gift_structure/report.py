"""Paired AP50 changes on fixed source splits. Read only complete shards."""
import argparse
import csv
import pickle
from pathlib import Path

import numpy as np

from structure import WORK, OUT, ORDER, PILOT, VIEWS, MODES, GAINS
from detection import top300, bootstrap
from continuous import calculate
from features import load_maps


def evaluate(items, classes, ids, predictions, name, modes, dest):
    pos=np.argsort(ids)
    ids=ids[pos]
    n=len(ids)
    gt=np.stack([np.bincount(items[i][1][1]['labels'],minlength=7) for i in ids])
    assert gt.sum(0).min()>0, gt.sum(0)
    weights=np.ones((1001,n),dtype='int32')
    weights[1:]=np.random.default_rng(891).multinomial(n,[1/n]*n,size=len(weights)-1)
    valid=(weights@gt>0).all(1)
    ref=np.load(WORK/'paired_ranking/gift.npy',mmap_mode='r')
    results={}
    continuous={}
    print(name,'images',n,'GT',gt.sum(0),'valid resamples',valid.sum()-1,flush=True)
    for key in ('full',)+modes:
        pred=ref[ids] if key=='full' else predictions[pos,modes.index(key)]
        results[key]=np.stack([bootstrap({i:top300(x) for i,x in zip(ids,pred[:,t])},items,ids,weights[valid]) for t in range(3)])
        calc=calculate(pred,items,ids)
        np.testing.assert_allclose(calc[:,:,0],results[key][:,:,0],atol=5e-5)
        continuous[key]=calc[:,:,1]
        print(key,results[key][:,:,0].mean(1).round(3),continuous[key].mean(1).round(3),flush=True)
    if n==len(ORDER):
        np.testing.assert_allclose(results['full'][:,:,0].mean(1),[76.82,76.46,69.60],atol=.006)
    np.savez(dest/f'{name}.npz',ids=ids,valid=valid,**results)
    with (dest/f'{name}.csv').open('w',newline='') as f:
        w=csv.writer(f)
        w.writerow(['comparison','view','ap50','lo','hi','continuous_ap50','resamples',*classes])
        pairs=[(m,None) for m in results]+[(m,'full') for m in modes]
        pairs+=([('project','sym'),('reverse','sym')] if modes==MODES else [('weak','strong')])
        for m,b in pairs:
            key=m if b is None else f'{m}-{b}'
            scores=results[m] if b is None else results[m]-results[b]
            cont=continuous[m] if b is None else continuous[m]-continuous[b]
            for v,x,z in zip((*VIEWS,'low-clean','defocus-clean','mean_shift'),
                             [*scores,scores[1]-scores[0],scores[2]-scores[0],scores[1:].mean(0)-scores[0]],
                             [*cont,cont[1]-cont[0],cont[2]-cont[0],cont[1:].mean(0)-cont[0]]):
                avg=x.mean(0)
                ci=np.percentile(avg[1:],[2.5,97.5])
                w.writerow([key,v,avg[0],*ci,z.mean(),len(avg)-1,*x[:,0]])
                if b=='full' and v in (*VIEWS,'mean_shift'):
                    print(key,v,np.round([avg[0],*ci,z.mean()],3),flush=True)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--pilot',action='store_true')
    parser.add_argument('--gain',action='store_true')
    args=parser.parse_args()
    modes=tuple(GAINS) if args.gain else MODES
    dest=OUT/'gain' if args.gain else OUT
    with (WORK/'size_gift/gift_clean.pkl').open('rb') as f:
        dump=pickle.load(f)
    items=sorted(zip(dump['paths'],dump['results']),key=lambda t:Path(t[0]).name)
    n=PILOT if args.pilot else len(ORDER)
    raw=np.empty((n,len(modes),3,900,11),np.float32)
    errors=[]
    if not args.gain:
        load_maps()
    for j in range(0,n,16):
        with np.load(dest/f'part_{j:04d}.npz') as f:
            np.testing.assert_array_equal(f['idx'],ORDER[j:j+16])
            np.testing.assert_array_equal(f['modes'],modes)
            raw[j:j+16]=f['raw']
            errors.extend(f['errors'])
    assert np.isfinite(raw).all()
    print('reference errors',len(errors),np.max(errors,axis=0))
    splits=[('pilot',slice(0,PILOT))] if args.pilot else [('heldout',slice(PILOT,None)),('all',slice(None))]
    if args.gain and not args.pilot:
        seen=set()
        for version in (1,2):
            for subset in ('held','support'):
                with np.load(OUT/f'tangent_{version}_{subset}.npz') as data:
                    seen.update(data['names'])
        assert len(seen)==256
        keep=np.array([Path(items[i][0]).stem not in seen for i in ORDER])
        assert keep.sum()==977
        splits=[('independent',keep),('all',slice(None))]
    for key,sl in splits:
        evaluate(items,dump['classes'],ORDER[sl],raw[sl],key,modes,dest)


if __name__=='__main__':
    main()
