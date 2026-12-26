"""Cross-category transfer of the box vs ring score, with pilot-only thresholds."""
import csv
import numpy as np

from axes import ORDER, OUT, PILOT, read

DEST = OUT/'controls'
CLASSES = ('bus','bike','car','motor','person','rider','truck')


def group(ids):
    data = [a for a in map(read,ids) if len(a['gt'])]
    return (np.concatenate([a['coords'] for a in data],axis=3).astype(float),
            np.concatenate([a['labels'] for a in data]),
            np.repeat([int(a['idx']) for a in data],[len(a['gt']) for a in data]))


def normalize(x):
    return x/np.linalg.norm(x,axis=-1,keepdims=True)


def main():
    train, y, _ = group(range(PILOT))
    test, labels, images = group(range(PILOT,len(ORDER)))
    print('pilot and held-out counts',np.bincount(y),np.bincount(labels))
    train = train[:,0]
    rng = np.random.default_rng(1029)
    # Withholding a class excludes its annotated instances, not other objects
    # from the same image. Full GIFT weights are unchanged and know all classes.
    rows = []
    for c, name in enumerate(CLASSES):
        pilot=train[:,:,y!=c,:]
        take=labels==c
        x=test[:,:,:,take,:]
        arg=np.flatnonzero(take)
        anchor=(pilot[:,0]-pilot[:,1]).mean(1)
        u=normalize(anchor)
        v=normalize((x[:,0,0]-x[:,0,1]).mean(1))
        align=(u*v).sum(-1)
        n=len(arg)
        print(name, n, 'alignment', round(align.mean(),3),flush=True)
        # Orient each random direction by the pilot mean. Midpoint of the pilot
        # box and ring means defines the threshold for each projection.
        rand=normalize(rng.normal(size=(128,*u.shape)))
        rand*=np.sign((rand*u).sum(-1,keepdims=True))
        axes=np.concatenate([u[None],rand],axis=0)
        center=pilot.mean((1,2))
        for t,view in enumerate(('clean','low_contrast','defocus','color_cast')):
            out=np.zeros((2,2,n))
            for start in range(0,len(axes),8):
                sl=axes[start:start+8]
                a,b=[np.einsum('pnd,kpd->kpn', x[:,t,j]-center[:,None], sl, optimize=True) for j in (0,1)]
                scores=np.stack([(a>b).mean(1), .5*((a>0).mean(1)+(b<=0).mean(1))],axis=1)
                if start==0:
                    out[0]=scores[0]
                    scores=scores[1:]
                out[1]+=scores.sum(0)/len(rand)
            for j,idx in enumerate(arg):
                rows.append([images[idx],c,view,*out[:,:,j].ravel()])
    with (DEST/'foreground.csv').open('w',newline='') as f:
        w=csv.writer(f)
        w.writerow(['view','metric','method','mean','lo','hi','valid',*CLASSES])
        n=len(ORDER)-PILOT
        weights=rng.multinomial(n,[1/n]*n,size=1000)
        weights=np.vstack([np.ones(n),weights])
        for view in ('clean','low_contrast','defocus','color_cast'):
            data=np.array([[i,c,*a] for i,c,v,*a in rows if v==view])
            summary=[]
            for c in range(7):
                part=data[data[:,1]==c]
                ij=np.argsort(ORDER)[part[:,0].astype(int)]-PILOT
                count=np.bincount(ij,minlength=n)
                agg=np.zeros((n,4))
                np.add.at(agg,ij,part[:,2:])
                den=weights @ count
                summary.append((weights @ agg)/np.where(den>0,den,np.nan)[:,None])
            stats=np.stack(summary)*100
            for k,metric in enumerate(('box_above_ring','balanced_accuracy')):
                for method,s in [('common',stats[:,:,k]),('random',stats[:,:,k+2]),('gain',stats[:,:,k]-stats[:,:,k+2])]:
                    z=s.mean(0)
                    valid=z[1:][np.isfinite(z[1:])]
                    lo,hi=np.percentile(valid,[2.5,97.5])
                    w.writerow([view,metric,method,z[0],lo,hi,len(valid),*s[:,0]])
                    print(view,metric,method,np.round([z[0],lo,hi],2))


if __name__ == '__main__':
    main()
