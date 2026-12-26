"""Separate shared changes of box/ring scores from their gap in held-out data."""
import csv
import numpy as np
from foreground import group, normalize, CLASSES, DEST
from axes import PILOT, ORDER

VIEWS = ['clean','low_contrast','defocus','color_cast']


def main():
    pilot,lab,_ = group(range(PILOT))
    data,labels,images = group(range(PILOT,len(ORDER)))
    n = len(ORDER)-PILOT
    weights = np.random.default_rng(1029).multinomial(n,[1/n]*n,size=1000)
    weights = np.vstack([np.ones(n),weights])
    results=[]
    for c in range(7):
        x=pilot[:,0][:,:,lab!=c]
        a,b=x.mean(2).transpose(1,0,2)
        scale = np.linalg.norm(a-b,axis=1)
        u = normalize(a-b)
        y=data[:,:,:,labels==c]
        signed = np.einsum('pvrnd,pd->pvrn', y-(a+b)[:,None,None,None,:]/2,u)/scale[:,None,None,None]
        fg,bg = signed.transpose(2,0,1,3)
        mid = (fg+bg)/2
        gap = fg-bg
        delta = mid-mid[:,:1]
        def accuracy(f,b):
            return .5*((f>0).astype(float)+(b<=0))
        base = accuracy(fg,bg)
        corrected = accuracy(fg-delta,bg-delta)
        gap_only = accuracy(mid+gap[:,:1]/2,mid-gap[:,:1]/2)
        # Independent-image reference: one global correction estimated in the
        # same view using only the pilot and excluding the evaluated class.
        pmid = pilot[:,:,:,lab!=c].mean((2,3))
        offset = np.einsum('pvd,pd->pv',pmid-pmid[:,:1],u)/scale[:,None]
        global_shift = accuracy(fg-offset[:,:,None],bg-offset[:,:,None])
        stats = {'TPR':fg>0, 'TNR':bg<=0, 'accuracy':base, 'paired_order':fg>bg,
                 'clean_mid_oracle':corrected,'clean_gap_oracle':gap_only,
                 'pilot_view_offset':global_shift,'mid_gain':corrected-base,
                 'gap_gain':gap_only-base,'pilot_gain':global_shift-base,
                 'mid_shift':delta,'gap_shift':gap-gap[:,:1]}
        vals = np.stack([z.mean(0) for z in stats.values()]).transpose(2,0,1)
        img=np.argsort(ORDER)[images[labels==c]]-PILOT
        count=np.bincount(img,minlength=n)
        buf=np.zeros((n,len(stats)*4))
        np.add.at(buf,img,vals.reshape(len(img),-1))
        den=weights@count
        results.append(((weights@buf)/np.where(den>0,den,np.nan)[:,None]).reshape(len(weights),len(stats),4))
    results=np.stack(results)*100
    with (DEST/'shift.csv').open('w',newline='') as f:
        w=csv.writer(f)
        w.writerow(['metric','view','macro','lo','hi',*CLASSES])
        for j,name in enumerate(stats):
            arr=results[:,:,j]
            for v,view in enumerate(VIEWS+['defocus-clean']):
                x=arr[:,:,v] if v<4 else arr[:,:,2]-arr[:,:,0]
                z=x.mean(0)
                lo,hi=np.nanpercentile(z[1:],[2.5,97.5])
                w.writerow([name,view,z[0],lo,hi,*x[:,0]])
                if v==2:
                    print(name, np.round([z[0],lo,hi],2))
    with (DEST/'foreground.csv').open() as f:
        ref=[float(row['mean']) for row in csv.DictReader(f) if row['method']=='common' and row['metric']=='balanced_accuracy']
        np.testing.assert_allclose(results[:,0,2].mean(0),ref)


if __name__=='__main__':
    main()
