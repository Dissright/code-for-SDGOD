"""Does clean support help through local ordering or between-image scores?"""
import csv
import pickle
from pathlib import Path

import numpy as np
import torch
from score_transfer import OUT, WORK, top, support, bootstrap


def separate(scores, changed, labels):
    # rank-only: fill changed ordering with native values. value-only: vice versa.
    rank = np.empty_like(scores)
    value = np.empty_like(scores)
    for c in np.unique(labels):
        ix = np.flatnonzero(labels==c)
        native = ix[np.argsort(-scores[ix],kind='stable')]
        new = ix[np.argsort(-changed[ix],kind='stable')]
        rank[new] = scores[native]
        value[native] = changed[new]
    return rank,value


def main():
    torch.set_num_threads(1)
    with (WORK/'size_gift/gift_clean.pkl').open('rb') as fp:
        d=pickle.load(fp)
    items=sorted(zip(d['paths'],d['results']),key=lambda p:Path(p[0]).name)
    assert all(Path(p).parents[2].name=='clean' for p,_ in items)
    n=len(items)
    assert n==996
    weights=np.ones((401,n),dtype='int32')
    weights[1:]=np.random.default_rng(891).multinomial(n,[1/n]*n,len(weights)-1)
    rows=[]
    for model in ('gift','base'):
        raw=np.load(WORK/f'paired_ranking/{model}.npy',mmap_mode='r')
        with (OUT/('transfer.csv' if model=='gift' else 'base.csv')).open() as f:
            expected={(r['view'],r['method']):float(r['ap']) for r in csv.DictReader(f) if r['ref']=='native'}
        clean=[top(p) for p in raw[:,0]]
        for j,view in [(2,'defocus'),(1,'low_contrast')]:
            det=np.stack([top(p) for p in raw[:,j]])
            s=np.clip(det[:,:,4].astype(float),1e-7,1-1e-7)
            z=np.log(s/(1-s)).astype('float32')
            mod=(np.log(s/(1-s))+np.stack([support(g,p) for g,p in zip(det,clean)])).astype('float32')
            rank,value=np.stack([separate(a,b,l) for a,b,l in zip(z,mod,det[:,:,5])],axis=1)
            ap={}
            for mode,score in [('native',det[:,:,4].copy()),('own_clean',mod),('rank',rank),('value',value)]:
                det[:,:,4]=score
                ap[mode]=bootstrap(det,items,range(n),weights)
                if (view,mode) in expected:
                    np.testing.assert_allclose(ap[mode][:,0].mean(),expected[view,mode],atol=1e-5)
            a,b,r,v=(ap[k] for k in ('native','own_clean','rank','value'))
            pairs={'all':b-a,'rank_only':r-a,'value_only':v-a,'rank_share':(r-a+b-v)/2,'value_share':(v-a+b-r)/2}
            np.testing.assert_allclose(pairs['rank_share']+pairs['value_share'],b-a,atol=1e-8)
            for name,change in pairs.items():
                m=change.mean(0)
                lo,hi=np.nanpercentile(m[1:],[2.5,97.5])
                rows.append(dict(model=model,view=view,component=name,delta=m[0],lo=lo,hi=hi,
                                 **dict(zip(d['classes'],change[:,0]))))
                print(model,view,name,np.round([m[0],lo,hi],3),flush=True)
    with (OUT/'within.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)


if __name__=='__main__':
    main()
