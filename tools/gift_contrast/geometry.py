"""Compare matched class distances on held-out source boxes. No fitted readout."""
import csv
import pickle
from pathlib import Path

import numpy as np
from axes import ORDER, OUT, PILOT, WORK, read, axis

DEST = OUT/'controls'


def triplets(labels, images, size, tol):
    # One anchor per eligible instance. Choose by geometry only. Match all three
    # widths and heights. Limit the imbalance in anchor-distance between partners.
    result = []
    for i, y in enumerate(labels):
        dist = abs(size-size[i]).max(1)
        eligible = (dist <= np.log(tol)) & (images != images[i])
        pos = np.flatnonzero(eligible & (labels == y))
        neg = np.flatnonzero(eligible & (labels != y))
        if not len(pos) or not len(neg):
            continue
        # Closest instance from each image, up to 32 choices on each side.
        def shortlist(idx):
            idx = idx[np.argsort(dist[idx], kind='stable')]
            return idx[np.sort(np.unique(images[idx], return_index=True)[1])[:32]]
        pos,neg = shortlist(pos), shortlist(neg)
        p,n = pos[:, None], neg[None, :]
        between = abs(size[p]-size[n]).max(2)
        imbalance = abs(dist[p]-dist[n])
        valid = (images[p] != images[n]) & (between <= np.log(tol)) & (imbalance <= np.log(1.04))
        if valid.any():
            cost = dist[p]+dist[n]+between+2*imbalance
            a,b = np.unravel_index(np.argmin(np.where(valid,cost,np.inf)),cost.shape)
            result.append((i,pos[a],neg[b]))
    return np.array(result).T


def main():
    with (WORK/'size_gift/gift_clean.pkl').open('rb') as f:
        dump = pickle.load(f)
    items = sorted(zip(dump['paths'],dump['results']),key=lambda p:Path(p[0]).name)
    design = np.load(DEST/'design.npz')
    U = design['axes']
    np.testing.assert_allclose(U[:,0],axis())
    data = [d for d in map(read, range(len(ORDER))) if len(d['gt'])]
    pil = set(ORDER[:PILOT])
    def stack(group):
        return np.concatenate([d['coords'][:,:,0]-d['coords'][:,:,1] for d in group],2).astype(float)
    pilot = stack([d for d in data if int(d['idx']) in pil])[:,0]
    test = [d for d in data if int(d['idx']) not in pil]
    x = stack(test)
    images = np.repeat([int(d['idx']) for d in test], [len(d['gt']) for d in test])
    labels = np.concatenate([d['labels'] for d in test])
    boxes = np.concatenate([items[int(d['idx'])][1][1]['bboxes'][d['gt']] for d in test]).astype(float)
    size = np.log(boxes[:,2:]-boxes[:,:2]+1)
    views = test[0]['views']
    # Energy concentration and dimension across 32 projections. Equalize the
    # projections using clean pilot RMS, never using labels to weight layers.
    norm = np.sqrt((pilot**2).sum(-1).mean(1))
    signed = np.einsum('pvnd,pkd->kpvn',x,U)
    centered = x-x.mean(axis=2,keepdims=True)
    total = (x**2).sum((2,3))
    var = (centered**2).sum((2,3))
    rows = []
    for k, name in enumerate(design['names']):
        s = signed[k]
        for t,v in enumerate(views):
            z = s[:,t]/norm[:,None]
            cov = np.cov(z)
            eig = np.linalg.eigvalsh(cov)
            rows.append([name,v,design['shares'][:,k].mean(), ((s[:,t]**2).sum(1)/total[:,t]).mean(),
                         (((s[:,t]-s[:,t].mean(1,keepdims=True))**2).sum(1)/var[:,t]).mean(),
                         eig[-1]/eig.sum(), eig.sum()**2/(eig@eig)])
    with (DEST/'energy.csv').open('w',newline='') as f:
        w=csv.writer(f)
        w.writerow(['direction','view','weight_fraction','contrast_fraction','centered_fraction','first_pc','participation_ratio'])
        w.writerows(rows)
    # For each triple compare responses in the same view. The same projection
    # normalization applies to all masks; distances add exactly across subspaces.
    rows=[]
    for tol in (1.2,1.1):
        i,p,n = triplets(labels, images, size, tol)
        assert np.all(labels[i]==labels[p]) and np.all(labels[i]!=labels[n])
        gt = labels[i]
        count = np.bincount(gt, minlength=7)
        assert count.min() > 0
        print('width/height ratio',tol,'anchors',len(i),count,'images',len(set(images[i])),flush=True)
        def win(distance_diff):
            return (distance_diff>0).astype(float)+.5*(distance_diff==0)
        geom = win(((size[i]-size[n])**2).sum(1)-((size[i]-size[p])**2).sum(1))
        # Fixed triplets. Resample image weights on all three roles, including
        # frequently reused gallery boxes. CIs are conditional on matching.
        rng=np.random.default_rng(9183)
        W=rng.multinomial(len(ORDER)-PILOT,[1/(len(ORDER)-PILOT)]*(len(ORDER)-PILOT),size=1000)
        rev=np.argsort(ORDER)-PILOT
        trip_w=np.prod([W[:,rev[images[a]]] for a in (i,p,n)],axis=0).astype(float)
        trip_w=np.vstack([np.ones(len(i)),trip_w])
        for t,view in enumerate(views):
            def difference(ids):
                d=(x[:,t,i,:]-x[:,t,ids,:])/norm[:,None,None]
                # advanced indexing can choose different layouts; force [layer,anchor,dim]
                assert d.shape == (32,len(i),6)
                full=(d**2).sum((0,2))
                cut=np.einsum('pnd,pkd->kpn',d,U)
                return full,(cut**2).sum(1)
            far,far_cut=difference(n)
            near,near_cut=difference(p)
            gap=far-near
            removed=far_cut-near_cut
            scores={'box_size':geom,'full':win(gap),'only_common':win(removed[0]),
                    'drop_common':win(gap-removed[0])}
            for key,ind in [('matched',slice(1,None,2)),('uniform',slice(2,None,2))]:
                scores['only_'+key]=win(removed[ind]).mean(0)
                scores['drop_'+key]=win(gap-removed[ind]).mean(0)
                for op in ('drop_','only_'):
                    scores[op+'common-'+key]=scores[op+'common']-scores[op+key]
            scores['drop_common-full']=scores['drop_common']-scores['full']
            a=np.stack(list(scores.values()),axis=1)
            macro=[]
            for c in range(7):
                weight=trip_w[:,gt==c]
                denominator=weight.sum(1,keepdims=True)
                macro.append((weight @ a[gt==c])/np.where(denominator>0,denominator,np.nan))
            byclass=np.stack(macro)*100
            for group,avg in [('macro',byclass.mean(0)),('micro',100*(trip_w @ a)/trip_w.sum(1,keepdims=True))]:
                for j,key in enumerate(scores):
                    vals=avg[:,j]
                    valid=vals[1:][np.isfinite(vals[1:])]
                    ci=np.percentile(valid,[2.5,97.5]) if len(valid)>100 else [np.nan]*2
                    rows.append([tol,view,group,key,len(i),vals[0],*ci,len(valid),*byclass[:,0,j]])
    with (DEST/'triplets.csv').open('w',newline='') as f:
        w=csv.writer(f)
        w.writerow(['size_ratio','view','average','contrast','n','correct','lo','hi','valid',*dump['classes']])
        w.writerows(rows)


if __name__ == '__main__':
    main()
