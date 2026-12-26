"""Paired image bootstrap for the source-only translation experiment."""
import argparse
import csv
import pickle
import time
from pathlib import Path

import numpy as np

from spec import (WORK, OUT, ORDER, VIEWS, STEP, VERSION, SHIFTS, STAGES, METRICS,
                  READS, DETECTION)

B = 1000
CLASSES = ('bus', 'bike', 'car', 'motor', 'person', 'rider', 'truck')
META = dict(views=VIEWS, stages=STAGES, reads=READS, metrics=METRICS,
            detection=DETECTION, version=VERSION)


def read_parts(end):
    with (WORK/'size_gift/gift_clean.pkl').open('rb') as fp:
        data = pickle.load(fp)
    assert tuple(data['classes']) == CLASSES
    items = sorted(zip(data['paths'], data['results']), key=lambda x: Path(x[0]).name)
    assert len(items) == len(ORDER) and len({Path(p).name for p, _ in items}) == len(items)
    rows = []
    errors = np.zeros(2)
    for j in range(0, end, STEP):
        ids = ORDER[j:j+STEP]
        with np.load(OUT/f'part_{j:04d}.npz', allow_pickle=False) as z:
            for key, expected in dict(META, idx=ids, shifts=SHIFTS[ids]).items():
                np.testing.assert_array_equal(z[key], expected)
            owner, gt, labels, x, det, err = (z[k] for k in ('owner','gt','labels','values','det','err'))
        n = len(owner)
        assert x.shape == (n,4,2,2,2,4,7) and det.shape == (n,4,2,2,4)
        assert np.isfinite(x).all() and np.isfinite(det).all()
        assert err.shape == (3*len(np.unique(owner)),2) and (err < [.002,1e-5]).all()
        errors = np.maximum(errors, err.max(0))
        assert np.isin(owner, ids).all() and len(set(zip(owner,gt))) == n
        np.testing.assert_array_equal(x[:,:,:,:,0,0], x[:,:,:,:,1,0])
        assert (x[:,0,0,...,0] == 1).all() and (x[...,0] <= x[...,1]).all()
        assert (x[...,0] <= x[...,2]).all() and (x[:,:,0,...,4] == 0).all()
        assert ((x[...,6] >= 0) == (x[:,0,0,0,0,0,6] >= 0)[:,None,None,None,None,None]).all()
        size = np.empty(n)
        for i in np.unique(owner):
            ann = items[i][1][1]
            m = owner == i
            assert (gt[m] >= 0).all()
            np.testing.assert_array_equal(labels[m], ann['labels'][gt[m]])
            boxes = ann['bboxes'][gt[m]].astype(float)
            size[m] = np.sqrt(np.prod(boxes[:,2:]-boxes[:,:2]+1, axis=1))
        rows.append((owner,labels,size,x,det,gt))
    print('max native box / score errors', *errors, flush=True)
    return tuple(map(np.concatenate, zip(*rows)))


def write(out, name, rows):
    path = out/(name+'.csv')
    tmp = path.with_suffix('.tmp')
    with tmp.open('w', newline='') as fp:
        w = csv.DictWriter(fp, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    tmp.replace(path)


def ratio(num, den):
    return np.divide(num, den, out=np.full_like(num, np.nan, dtype=float), where=den > 0)


def interval(samples):
    good = samples[1:][np.isfinite(samples[1:])]
    lo, hi = np.quantile(good,[.025,.975]) if len(good) else (np.nan,np.nan)
    return dict(estimate=samples[0], lo=lo, hi=hi, valid_boot=len(good))


def aggregate(w, image, data):
    # One row per original image, including images without eligible instances.
    total = np.zeros((w.shape[1], data.shape[1]), dtype=np.float64)
    np.add.at(total, image, data)
    return w @ total


def paired(x, label, image, w, mask, metric, rows, grouped):
    # Input is [object, view, moved, readout, mode, stage]. Resample the same
    # images for all conditions. Keep a fixed class set in each bootstrap.
    x = x[mask]
    if not len(x):
        return
    y, im = label[mask], image[mask]
    names = []
    parts = []
    for k in np.unique(y):
        m = y == k
        names.append(CLASSES[k])
        flat = x[m].reshape(m.sum(), -1)
        parts.append(aggregate(w, im[m], np.column_stack((np.ones(m.sum()), flat))))
    totals = np.stack(parts, axis=1)
    means = ratio(totals[:,:,1:], totals[:,:,:1])
    pooled = totals.sum(axis=1)
    for weight, v in [('object',ratio(pooled[:,1:],pooled[:,:1])), ('class',means.mean(1))]:
        a = v.reshape((len(w),)+x.shape[1:])
        d = a[:,:,:,:,1,:] - a[:,:,:,:,0,:]
        for i, view in enumerate(VIEWS):
            contrasts = {'still':d[:,i,0], 'moved':d[:,i,1], 'translation':d[:,i,1]-d[:,i,0]}
            if i:
                contrasts['moved_minus_clean'] = d[:,i,1]-d[:,0,1]
                contrasts['interaction'] = d[:,i,1]-d[:,i,0]-d[:,0,1]+d[:,0,0]
            for contrast, arr in contrasts.items():
                for r, s in np.ndindex(arr.shape[1:]):
                    rows.append(dict(metric=metric,weight=weight,n=len(x),classes=len(names),view=view,
                                     contrast=contrast,read=READS[r],stage=STAGES[s],
                                     **interval(arr[:,r,s])))
    # Per-class and leave-one-class-out point estimates. The latter weights classes equally.
    a = means[0].reshape((len(names),)+x.shape[1:])
    for j, name in enumerate(names):
        for group, subset in [('only',a[j:j+1]), ('omit',np.delete(a,j,axis=0))]:
            if not len(subset):
                continue
            z = subset.mean(0)
            for i, r, s in np.ndindex(len(VIEWS),len(READS),len(STAGES)):
                d = z[:,:,r,1,s] - z[:,:,r,0,s]
                grouped.append(dict(metric=metric,group=group,category=name,view=VIEWS[i],read=READS[r],
                                    stage=STAGES[s],off=z[i,1,r,0,s],gift=z[i,1,r,1,s],moved=d[i,1],
                                    still=d[i,0],moved_minus_clean=d[i,1]-d[0,1],
                                    interaction=d[i,1]-d[i,0]-d[0,1]+d[0,0]))


def retrieval(out, x, label, image, w):
    rows, grouped, summary = [], [], []
    for k, metric in enumerate(METRICS):
        val = x[...,k]
        valid = val[:,0,0,0,0,0] >= 0 if metric == 'peer' else np.ones(len(val),bool)
        if not valid.any():
            continue
        paired(val,label,image,w,valid,metric,rows,grouped)
        per_class = [val[valid & (label==j)].mean(0,dtype=float) for j in np.unique(label[valid])]
        for weight, z in [('class',np.mean(per_class,axis=0)),('object',val[valid].mean(0,dtype=float))]:
            for i, m, r, s in np.ndindex(4,2,2,4):
                off, gift = z[i,m,r,:,s]
                summary.append(dict(metric=metric,weight=weight,view=VIEWS[i],moved=m,read=READS[r],
                                    stage=STAGES[s],n=valid.sum(),classes=len(per_class),off=off,gift=gift,
                                    delta=gift-off))
    write(out,'summary',summary)
    write(out,'paired',rows)
    write(out,'by_class',grouped)


def matched(outcomes, strata, case, control, image, w):
    # Within common strata, compare cases with controls. Recompute the case
    # distribution and both group means in each image bootstrap replicate.
    common = np.intersect1d(strata[case],strata[control])
    if not len(common):
        return 0, 0, 0, np.full((len(w),outcomes.shape[1]),np.nan)
    a, b = [m & np.isin(strata,common) for m in (case,control)]
    def totals(mask):
        ii = image[mask]
        key = np.searchsorted(common,strata[mask])
        data = np.column_stack([np.ones(len(ii)),outcomes[mask]])
        # Avoid multiplying dense matrices of mostly empty image-stratum cells.
        ans = np.zeros((len(w),len(common),data.shape[1]))
        for j in range(len(common)):
            used = key == j
            ans[:,j] = w[:,ii[used]] @ data[used]
        return ans
    u,v = totals(a),totals(b)
    weights = np.where(v[:,:,:1]>0,u[:,:,:1],0.)
    scale = np.divide(weights,v[:,:,:1],out=np.zeros_like(weights),where=v[:,:,:1]>0)
    diff = np.where(weights>0,u[:,:,1:]-scale*v[:,:,1:],0.)
    return a.sum(), b.sum(), len(np.unique(image[a])), ratio(diff.sum(1),weights.sum(1))


def association(out, x, det, label, size, image, w, ranks):
    groups, links = [], []
    # Stratify by class, sqrt(original box area), and GIFT clean score for
    # the evaluation position. No scores from the perturbed image enter strata.
    base = label*4 + np.digitize(size,[48,80,128])
    for i in range(1,len(VIEWS)):
        for r, read in enumerate(READS):
            for k in (0,1,2):
                hits = x[:,:,1,r,:,-1,k] == 1
                valid = hits[:,0].all(1)
                a,b = hits[:,i].T
                masks = dict(lost=valid&a&~b, gained=valid&~a&b, retained=valid&a&b,
                             neither=valid&~a&~b, excluded=~valid)
                assert np.all(np.sum(list(masks.values()),axis=0)==1)
                for m in (1,0):
                    clean = det[:,0,m].astype(float)
                    change = det[:,i,m]-clean
                    # GIFT change alone and relative to the off path on the same object.
                    if not m and i < 3 and ranks is not None:
                        change = np.concatenate([change,ranks[:,i]-ranks[:,0]],axis=-1)
                    y = np.column_stack([change[:,1],change[:,1]-change[:,0]])
                    fields = [p+t for p in ('gift_','relative_') for t in DETECTION+('top300_hit','win')]
                    available = [p+t for p in ('gift_','relative_')
                                 for t in (DETECTION+('top300_hit','win'))[:change.shape[-1]]]
                    desc = dict(view=VIEWS[i],read=read,retrieval=METRICS[k],eval_moved=m)
                    for name, ix in masks.items():
                        z = dict(desc,group=name,n=ix.sum(),images=len(np.unique(image[ix])),
                                 mean_size=size[ix].mean() if ix.any() else np.nan)
                        z.update(dict.fromkeys(fields,np.nan))
                        for key, data in [('clean_score',clean[:,1,2]),('clean_iou',clean[:,1,0]),
                                          *zip(available,y.T)]:
                            z[key] = data[ix].mean() if ix.any() else np.nan
                        groups.append(z)
                    strata = base*4+np.digitize(clean[:,1,2],[.25,.5,.75])
                    for name, ref in [('lost','retained'),('gained','retained'),('lost','gained')]:
                        n, n0, imgs, samples = matched(y,strata,masks[name],masks[ref],image,w)
                        for j,field in enumerate(available):
                            links.append(dict(desc,case=name,reference=ref,metric=field,n_case=masks[name].sum(),
                                              n_matched=n,matched_images=imgs,n_control=n0,
                                              **interval(samples[:,j])))
    write(out,'groups',groups)
    write(out,'association',links)


def report(out, ids, data):
    out.mkdir(exist_ok=True,parents=True)
    index = np.full(len(ORDER),-1)
    index[ids] = np.arange(len(ids))
    mask = index[data[0]] >= 0
    owner,label,size,x,det,gt = (a[mask] for a in data)
    ranks = None
    if (OUT/'ranks.npz').exists():
        with np.load(OUT/'ranks.npz') as f:
            np.testing.assert_array_equal(f['panel'],ORDER[:384])
            ix = f['start'][owner]+gt
            np.testing.assert_array_equal(f['owner'][ix],owner)
            np.testing.assert_array_equal(f['label'][ix],label)
            top = f['top'][ix]
            np.testing.assert_allclose(np.where(top>0,det[:,:3,0,:,2],0),top,atol=1e-5)
            ranks = np.stack([top>0,f['win'][ix]],axis=-1)
    image = index[owner]
    rng = np.random.default_rng(891)
    w = np.vstack([np.ones(len(ids)),rng.multinomial(len(ids),np.full(len(ids),1/len(ids)),size=B)])
    counts = []
    for j, name in enumerate(CLASSES+('all',)):
        m = label==j if name!='all' else np.ones(len(label),bool)
        counts.append(dict(category=name,source_images=len(ids),eligible_images=len(np.unique(image[m])),
                           n=m.sum(),peer=(x[m,0,0,0,0,0,6]>=0).sum()))
    write(out,'counts',counts)
    retrieval(out,x,label,image,w)
    association(out,x,det,label,size,image,w,ranks)
    from digest import summarize
    summarize(out)
    print(out.name, counts[-1], flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--end',type=int,default=len(ORDER),help='first N images in the fixed random order')
    end = parser.parse_args().end
    if not 0 < end <= len(ORDER):
        parser.error('end must be between 1 and 996')
    if end == len(ORDER):
        # Another worker may still hold a shard lock when the first manager exits.
        for _ in range(60):
            if all((OUT/f'part_{j:04d}.npz').exists() for j in range(0,end,STEP)):
                break
            time.sleep(5)
    data = read_parts(end)
    if end < len(ORDER):
        report(OUT/f'preview_{end}',ORDER[:end],data)
    else:
        for name, ids in [('explore',ORDER[:384]),('check',ORDER[384:]),('all',ORDER)]:
            report(OUT/name,ids,data)


if __name__=='__main__':
    main()
