"""Can a single-image patch mean restore a fixed source box/ring threshold?"""
import argparse
import csv
import numpy as np
from axes import ORDER, PILOT
from foreground import group, normalize, CLASSES, DEST

VIEWS = ['clean','low_contrast','defocus','color_cast']


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--end',type=int,default=len(ORDER))
    args=p.parse_args()
    end=args.end
    assert PILOT<end<=len(ORDER)
    parts=[]
    for j in range(0,end,16):
        with np.load(DEST/'patches'/f'mean_{j:04d}.npz') as f:
            np.testing.assert_array_equal(f['idx'][:end-j],ORDER[j:min(j+16,end)])
            np.testing.assert_array_equal(f['views'],VIEWS)
            parts.append(f['means'][:end-j])
    means=np.concatenate(parts).astype(float).transpose(2,1,0,3)
    pilot,lab,_=group(range(PILOT))
    data,labels,images=group(range(PILOT,end))
    if len(np.unique(labels)) != 7:
        raise ValueError('Need all seven classes to compute the macro average. Increase --end.')
    n=end-PILOT
    idx=np.argsort(ORDER)[images]
    assert idx.min()>=PILOT and idx.max()<end
    weights=np.random.default_rng(1029).multinomial(n,[1/n]*n,size=1000)
    weights=np.vstack([np.ones(n),weights])
    # A single global pivot from clean images, no test labels for estimating
    # the correction. Cross-class exclusion only defines the diagnostic readout.
    center=means[:,0,:PILOT].mean(1)
    offset=means-center[:,None,None]
    stats=[]
    for c in range(7):
        take=labels==c
        fg,bg=pilot[:,0][:,:,lab!=c].mean(2).transpose(1,0,2)
        u=normalize(fg-bg)
        shift=np.einsum('pvnd,pd->pvn',offset[:,:,idx[take]],u)
        x=data[:,:,:,take]-(fg+bg)[:,None,None,None,:]/2
        a,b=np.einsum('pvrnd,pd->rpvn',x,u)
        def accuracy(delta):
            return .5*((a>delta).astype(float)+(b<=delta))
        base=accuracy(0.)
        corrected=accuracy(shift)
        # Diagnostic only: paired clean test reference to exclude scene content.
        oracle=accuracy(shift-shift[:,:1])
        measures={'baseline':base,'single':corrected,'single_gain':corrected-base,
                  'paired_oracle':oracle,'paired_gain':oracle-base,
                  'single_tpr':a>shift,'single_tnr':b<=shift}
        vals=np.stack([z.mean(0) for z in measures.values()]).transpose(2,0,1)
        ids=idx[take]-PILOT
        cnt=np.bincount(ids,minlength=n)
        buf=np.zeros((n,len(measures)*4))
        if len(ids):
            np.add.at(buf,ids,vals.reshape(len(ids),-1))
        den=weights@cnt
        stats.append(((weights@buf)/np.where(den>0,den,np.nan)[:,None]).reshape(len(weights),len(measures),4))
    stats=np.stack(stats)*100
    with (DEST/f'patch_{n}.csv').open('w',newline='') as f:
        w=csv.writer(f)
        w.writerow(['metric','view','macro','lo','hi','valid',*CLASSES])
        for j,name in enumerate(measures):
            values=stats[:,:,j]
            for v,view in enumerate(VIEWS+['defocus-clean']):
                x=values[:,:,v] if v<4 else values[:,:,2]-values[:,:,0]
                z=x.mean(0)
                valid=z[1:][np.isfinite(z[1:])]
                lo,hi=np.percentile(valid,[2.5,97.5]) if len(valid) else (np.nan,np.nan)
                w.writerow([name,view,z[0],lo,hi,len(valid),*x[:,0]])
                print(name,view,np.round([z[0],lo,hi],2))
    if end==len(ORDER):
        with (DEST/'shift.csv').open() as f:
            ref=[float(r['macro']) for r in csv.DictReader(f) if r['metric']=='accuracy' and r['view'] in VIEWS]
            np.testing.assert_allclose(stats[:,0,0].mean(0),ref)


if __name__=='__main__':
    main()
