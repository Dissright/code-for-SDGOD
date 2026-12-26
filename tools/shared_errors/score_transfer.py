"""Probe transfer of local score changes from a separate frozen-backbone detector."""
import csv
import argparse
import pickle
import sys
from pathlib import Path

import numpy as np
import torch

WORK = Path(__file__).resolve().parents[2]/'work_dirs'
OUT = WORK/'shared_errors'
sys.path.insert(0,str(WORK/'scale_swap'))
from ap_stats import bootstrap
from errors import overlap


def top(raw):
    s, k = torch.from_numpy(raw[:,4:].copy()).flatten().topk(300)
    k = k.numpy()
    return np.column_stack((raw[k//7,:4],s.numpy(),k%7)).astype('float32')


def support(gift, base):
    # At the GIFT box, find strongest same-label supporting detection. No GT.
    out = np.zeros(len(gift),dtype='float32')
    for k in range(7):
        m = gift[:,5]==k
        p = base[base[:,5]==k]
        iou = overlap(gift[m],p)
        out[m] = np.where(iou>=.5,p[:,4],0.).max(1,initial=0)
    return out


def variants(gift, a, b, own):
    # Sigmoid is monotonic. Only reorder the existing top-300 by modified logits.
    s = np.clip(gift[:,:,4].astype(float),1e-7,1-1e-7)
    z = np.log(s/(1-s))
    yield 'native',gift
    for method, shift in [('same',b),('clean',a),('change',a-b),('reverse',b-a),('own_clean',own)]:
        d = gift.copy()
        d[:,:,4] = z+shift
        yield method,d


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--base-only',action='store_true',help='Repeat only self-reference on the frozen-backbone baseline')
    args = parser.parse_args()
    torch.set_num_threads(1)
    OUT.mkdir(exist_ok=True)
    with (WORK/'size_gift/gift_clean.pkl').open('rb') as f:
        dump = pickle.load(f)
    items = sorted(zip(dump['paths'],dump['results']),key=lambda row:Path(row[0]).name)
    n = len(items)
    assert n==996 and all(Path(p).parents[2].name=='clean' for p,_ in items)
    gift,base = [np.load(WORK/f'paired_ranking/{name}.npy',mmap_mode='r') for name in ('gift','base')]
    assert gift.shape==base.shape==(n,3,900,11)
    model = 'base' if args.base_only else 'gift'
    if args.base_only:
        gift = base
    with np.load(WORK/f'gift_transfer/{model}.npz') as ref:
        native = ref['ap'][:,:,0]
    weights=np.ones((401,n),dtype='int32')
    weights[1:]=np.random.default_rng(891).multinomial(n,[1/n]*n,len(weights)-1)
    rows=[]
    for j,view in [(2,'defocus'),(1,'low_contrast')]:
        original = np.stack([top(x) for x in gift[:,j]])
        own = np.stack([support(g,top(p)) for g,p in zip(original,gift[:,0])])
        if args.base_only:
            a = b = own
        else:
            a,b = [np.stack([support(g,top(p)) for g,p in zip(original,base[:,k])]) for k in (0,j)]
        results = {}
        for method,dets in variants(original,a,b,own):
            if args.base_only and method not in ('native','own_clean'):
                continue
            ap = bootstrap(dets,items,range(n),weights)
            if method=='native':
                np.testing.assert_allclose(ap[:,0],native[j],atol=.00001)
            results[method]=ap
        for method,ap in results.items():
            refs = {'change':['native','clean','same'],'own_clean':['native','clean']}
            for ref in (['native'] if args.base_only else refs.get(method,['native'])):
                diff=ap-results[ref]
                macro=diff.mean(0)
                lo,hi=np.nanpercentile(macro[1:],[2.5,97.5])
                loo=(diff[:,0].sum()-diff[:,0])/6
                rows.append(dict(view=view,method=method,ref=ref,ap=ap[:,0].mean(),delta=macro[0],lo=lo,hi=hi,
                                 loo_min=loo.min(),loo_max=loo.max(),**dict(zip(dump['classes'],diff[:,0]))))
                print(view,method,ref,np.round([ap[:,0].mean(),macro[0],lo,hi,loo.min(),loo.max()],3),flush=True)
    with (OUT/('base.csv' if args.base_only else 'transfer.csv')).open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__=='__main__':
    main()
