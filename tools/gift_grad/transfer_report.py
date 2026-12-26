"""Paired, two-sided resampling of support batches and held source images."""
import csv
import numpy as np
from transfer import OUT


def draws(n,seed):
    return np.vstack([np.ones(n),np.random.default_rng(seed).multinomial(n,np.full(n,1/n),size=2000)])/n


def stats(y):
    return [y[0],*np.percentile(y[1:],[2.5,97.5])]


def write(name,header,rows):
    with (OUT/name).open('w',newline='') as f:
        writer = csv.writer(f)
        writer.writerow(header.split())
        writer.writerows(rows)


def paired(x,left,right):
    # [support, test, ...] -> [draw, ...]. Each side is sampled once per draw.
    a,b = x.shape[:2]
    assert left.shape[1]==a and right.shape[1]==b
    values = (left@x.reshape(a,-1)).reshape(len(left),b,-1)
    y = np.einsum('ijk,ij->ik',values,right).reshape(len(left),*x.shape[2:])
    np.testing.assert_allclose(y[0],x.mean((0,1)),atol=1e-10)
    return y


def main():
    left,right = draws(32,73910),draws(64,73911)
    blocks = np.repeat(draws(16,73912)/2,2,axis=1)
    single = draws(64,73913)
    results,shifts,meta = [],[],[]
    with np.load(OUT/'transfer.npz') as f:
        methods = list(f['methods'])
        idx = methods.index
        held = list(f['held'])+['mean5']
        for split in ('new','prior'):
            info = f[split+'_meta']
            for name,column in zip(f['diagnostics'],info.T):
                meta.append([split,name,column.mean(),np.median(column),column.min(),column.max()])
            for scale in ['cosine','loss','conditioned_cosine','conditioned_loss']:
                key = 'conditioned' if scale.startswith('conditioned') else 'response'
                y = f[split+'_'+key].transpose(0,2,1,3)
                if scale.endswith('cosine'):
                    y = y/f['norms'][None,:,None,:]
                    assert np.abs(y).max()<=1.0000001
                y = np.concatenate([y,y[...,1:].mean(-1,keepdims=True)],axis=-1)
                contrasts = [(name,None) for name in methods]
                contrasts.extend((name,'average') for name in methods if name!='average')
                contrasts.extend(('consensus',name) for name in ('clean','equal_norm','unit_views','shrink','angle_match','other_mask','other_center','direct_sign'))
                for first,second in contrasts:
                    x = y[:,:,idx(first)]
                    if second:
                        x = x-y[:,:,idx(second)]
                    # Different-pair masks create dependence within four-image blocks.
                    dep = any(m in ('other_mask','other_center') for m in (first,second))
                    res = paired(x,blocks if dep else left,right)
                    for v,values,batch in zip(held,res.T,x.mean(1).T):
                        row = [split,scale,v,first,second or 'none',*stats(values),int((batch>0).sum())]
                        results.append(row)
                        if scale=='cosine' and first=='consensus' and second=='average':
                            print(*row[:5],np.round(row[5:8],6),row[8])
            x = f[split+'_shift'].transpose(0,2,1,3)
            # Add descriptive averages over the support and held-out views.
            x = np.concatenate([x,x.mean(2,keepdims=True)],axis=2)
            x = np.concatenate([x,x.mean(3,keepdims=True)],axis=3)
            for s,name in enumerate([*f['support'][1:],'mean3']):
                res = paired(x[:,:,s],single,right)
                for view,values in zip(held[1:],res.T):
                    shifts.append([split,name,view,*stats(values)])
    write('transfer.csv','split metric held direction subtract value lo hi positive_batches',results)
    write('transfer_shift.csv','split support held cosine lo hi',shifts)
    write('transfer_meta.csv','split metric mean median min max',meta)


if __name__=='__main__':
    main()
