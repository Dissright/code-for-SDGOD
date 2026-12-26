"""Check consistency of first-order loss sensitivity across source views and splits."""
import csv
import numpy as np
from structure import OUT


def main():
    rng=np.random.default_rng(2771)
    rows=[]
    names=[]
    for ver in [1,2]:
        for key in ['support','held']:
            with np.load(OUT/f'tangent_{ver}_{key}.npz') as data:
                x=data['x'].reshape(64,-1,2,2).sum(-1)
                labels=data['labels']
                names.extend(data['names'])
            if ver==1:
                labels[1]='dim'
            b=rng.multinomial(64,[1/64]*64,10000)/64
            for j,path in enumerate(['toward_project','shrink_alpha']):
                for i,label in enumerate(labels):
                    v=x[:,i,j]
                    diff=v-x[:,0,j]
                    boot=b@diff
                    mean_ci=np.percentile(b@v,[2.5,97.5])
                    ci=np.percentile(boot,[2.5,97.5])
                    loo=(diff.sum()-diff)/63
                    val=[ver,key,label,path,v.mean(),*mean_ci,diff.mean(),*ci,
                         np.median(diff),np.sort(diff)[6:-6].mean(),(diff<0).sum(),loo.min(),loo.max()]
                    rows.append(val)
                    if j==1:
                        print(ver,key,label,np.round(val[4:],4))
    assert len(set(names))==256
    with (OUT/'paired.csv').open('w',newline='') as f:
        w=csv.writer(f)
        w.writerow(['version','split','view','path','mean','lo','hi','delta','delta_lo','delta_hi',
                    'delta_median','delta_trim','delta_neg','delta_loo_min','delta_loo_max'])
        w.writerows(rows)


if __name__=='__main__':
    main()
