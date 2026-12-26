"""Use exact Gram matrices. Both train and test images are resampled independently."""
from pathlib import Path
import csv
import numpy as np

OUT = Path(__file__).resolve().parents[2]/'work_dirs/gift_grad'
VIEWS = ['clean','contrast','blur','jpeg','repeat']
N = 64


def summary(x):
    return [x[0],*np.percentile(x[1:],[2.5,97.5])]


def save(path,header,data):
    with (OUT/path).open('w',newline='') as f:
        w = csv.writer(f)
        w.writerow(header.split())
        w.writerows(data)


def normalize(k):
    d = np.sqrt(k.diagonal())
    assert (d>0).all()
    return k/d[:,None]/d[None,:]


def packed(x, y):
    return (x*y).sum(-1)


def main():
    rng = np.random.default_rng(9411)
    draws = 2000
    index = np.vstack([np.arange(N),rng.integers(N,size=(draws,N))])
    train = np.eye(N)[index].mean(1)
    test = np.vstack([np.ones(N),rng.multinomial(N,np.full(N,1/N),size=draws)])/N
    with np.load(OUT/'gram.npz') as z:
        np.testing.assert_array_equal(z['views'],VIEWS)
        assert len(set(z['names']))==2*N
        print('labels per split',z['labels'].reshape(2,N,-1).sum(1))
        print('mean losses',z['loss'].reshape(2,N,-1).mean(1).round(3))
        parts = {k:z[k] for k in ('hra_u','alpha','gate','diag_scale','beta')}
    total = sum(parts.values())
    views = np.arange(10*N).reshape(2*N,5).T
    fit,held = views[:,:N],views[:,N:]
    selection, align, components, held_rows = [],[],[],[]
    tests = [(v,held[i]) for i,v in enumerate(VIEWS[:4])]
    def quad(k,a,b):
        return packed(a@k,b)
    for group,raw in [('all',total),('rotation',parts['hra_u']+parts['alpha']+parts['gate']),
                      ('scaling',parts['diag_scale']+parts['beta']),('vectors',parts['hra_u']+parts['diag_scale']+parts['gate']),*parts.items()]:
        k = normalize(raw)
        tr0,tr1 = fit[:2]
        sim = k[tr0,tr1]
        for t,view in enumerate(VIEWS):
            diag = np.diag(raw)[views[t]]/np.diag(total)[views[t]]
            row = k[np.ix_(tr0,fit[t])]
            own = np.diag(row)
            other = (row.sum()-own.sum())/(N*(N-1))
            components.append([group,view,100*diag.mean(),own.mean(),other,np.median(own)])
        # A train image is high or low agreement solely by its clean/contrast pair.
        # Recompute the median split inside each bootstrap sample.
        ordered = np.take_along_axis(index,np.argsort(sim[index],axis=1,kind='stable'),axis=1)
        lo,hi = [np.eye(N)[ii].mean(1) for ii in np.split(ordered,2,axis=1)]
        train2 = np.hstack([train,train])/2
        zero = np.zeros_like(train)
        train0 = np.hstack([train,zero])
        train1 = np.hstack([zero,train])
        both = np.r_[tr0,tr1]
        gram = k[np.ix_(both,both)]
        choices = dict(clean=train0,contrast=train1,mean=train2,
                       high=np.hstack([hi,zero]),low=np.hstack([lo,zero]),
                       high_pair=np.hstack([hi,hi])/2,low_pair=np.hstack([lo,lo])/2)
        raw_weight = np.sqrt(np.diag(total)[tr0])
        choices['raw_clean'] = train0*np.r_[raw_weight,raw_weight]
        normed = {name:w/np.sqrt(quad(gram,w,w))[:,None] for name,w in choices.items()}
        for view,idx in tests:
            link = k[np.ix_(both,idx)]
            # Average cosine of one training image with an independent held-out image.
            a = link[:N]@test.T
            by_image = {'all':packed(train,a.T),'high':packed(hi,a.T),'low':packed(lo,a.T)}
            by_image['high-low'] = by_image['high']-by_image['low']
            for method,y in by_image.items():
                selection.append([group,view,method,*summary(y)])
            # Fixed L2 radius for the entire direction, not for each component.
            y = {name:quad(link,w,test) for name,w in normed.items()}
            for first,second in [('high','low'),('high_pair','low_pair'),('high','clean'),
                                 ('mean','clean'),('high_pair','mean'),('clean','raw_clean')]:
                y[first+'-'+second] = y[first]-y[second]
            for name,val in y.items():
                align.append([group,view,name,*summary(val)])
            # The radius of a resampled high-dimensional mean is inflated by duplicates.
            # Also report conditional intervals for the actual fixed support direction.
            for scale in ('cosine','loss'):
                probe = link if scale=='cosine' else link*np.sqrt(np.diag(raw)[idx])[None,:]
                cond = {name:test@(weights[0]@probe) for name,weights in normed.items()}
                for first,second in [('high','low'),('high_pair','low_pair'),('high','clean'),
                                     ('mean','clean'),('high_pair','mean'),('clean','raw_clean')]:
                    cond[first+'-'+second] = cond[first]-cond[second]
                for name,val in cond.items():
                    if scale=='cosine':
                        np.testing.assert_allclose(val[0],y[name][0],atol=1e-10)
                    held_rows.append([group,view,scale,name,*summary(val)])
            if group=='all':
                print(view, 'random pair',np.round(summary(by_image['all']),5), 'high-low pair',np.round(summary(by_image['high-low']),5))
                for name in ('clean','mean','high-low','high_pair-mean','mean-clean'):
                    print(name,np.round(summary(y[name]),5))
    save('geometry.csv','group view energy_pct same_image different_train median_same',components)
    save('individual.csv','group view method cosine lo hi',selection)
    save('held.csv','group view scale method value lo hi',held_rows)
    save('pooled.csv','group view method cosine lo hi',align)


if __name__=='__main__':
    main()
