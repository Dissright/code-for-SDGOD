"""Symmetric two-factor decomposition on paired images with cached reference paths."""
import csv
import pickle
from pathlib import Path
import numpy as np
from structure import OUT, ORDER, WORK, MODES, VIEWS
from calibrate import DEST as SOURCE, REF, factors
from spaces import SPACES
from response_detection import evaluate
from detection import bootstrap, top300
from integral import measure, check
from errors import overlap

DEST = OUT/'fixed_query'
NAMES = ('project',*SPACES)
PAIRS = [(r,m) for k in range(1,4) for r,m in [(0,k),(k,0)]]
METRICS = ['AP50','integral','beats_bg','top_class','beats_class_bg','best_box_class',
           'AP50_no_bg','AP50_minus_no_bg']


def load(end):
    f = factors()
    base, crossed, errors = [], [], []
    for j in range(REF,end,16):
        filename = f'part_{j:04d}.npz'
        with np.load(OUT/filename) as a, np.load(SOURCE/filename) as b:
            for d, names in [(a,MODES),(b,SPACES)]:
                np.testing.assert_array_equal(d['idx'], ORDER[j:j+16])
                np.testing.assert_array_equal(d['modes'], names)
            np.testing.assert_array_equal(b['factors'],f)
            base.append(np.concatenate([a['raw'][:,[MODES.index('project')]],b['raw']],1))
    for j in range(REF,end,8):
        with np.load(DEST/f'part_{j:04d}.npz') as z:
            np.testing.assert_array_equal(z['idx'],ORDER[j:j+8])
            np.testing.assert_array_equal(z['pairs'],PAIRS)
            np.testing.assert_array_equal(z['views'],VIEWS)
            np.testing.assert_array_equal(z['names'],NAMES)
            np.testing.assert_array_equal(z['factors'],f)
            crossed.append(z['cross'])
            errors.append(z['errors'])
    err = np.concatenate(errors).reshape(-1,3)
    print('native checks, replay checks, max errors',len(err),(err[:,2]>=0).sum(),err.max(0))
    assert len(err)==12*(end-REF) and (err[:,2]>=0).sum()==12*len(errors)
    assert (err.max(0)<[.002,1e-5,1e-5]).all()
    ids = ORDER[REF:end]
    order = np.argsort(ids)
    base = np.concatenate(base)[order]
    cross = np.concatenate(crossed)[order]
    assert base.shape==(len(ids),4,3,900,11) and cross.shape==(len(ids),3,6,900,7)
    assert np.isfinite(cross).all() and np.isfinite(base).all()
    return np.sort(ids),base,cross


def metrics(raw, items, ids, weights, counts):
    anns = [items[i][1][1] for i in ids]
    det = {i:top300(x) for i,x in zip(ids,raw)}
    ap = bootstrap(det,items,ids,weights)
    # Post-selection oracle. No replacement candidates, and ignored regions also block removal.
    filtered = {}
    for i,ann in zip(ids,anns):
        gt = np.concatenate([ann['bboxes'],ann['bboxes_ignore']])
        filtered[i] = det[i][overlap(det[i][:,:4],gt).max(1,initial=0)>=.1]
    no_bg = bootstrap(filtered,items,ids,weights)
    integral = measure(raw,anns,weights)
    sums = np.zeros((len(ids),7,4))
    for j,(x,ann) in enumerate(zip(raw,anns)):
        y = evaluate(x,ann)
        np.add.at(sums[j],ann['labels'],y[:,2:])
    # All annotated targets. Coverage is identical for both score sources on a fixed path.
    hit = (weights@sums.reshape(len(ids),-1)).reshape(len(weights),7,4)
    acc = 100*hit/counts[:,:,None]
    return np.stack([ap,integral,*acc.transpose(2,1,0),no_bg,ap-no_bg])


def terms(data,k):
    aa, ab, ba, bb = (data[p] for p in [(0,0),(0,k),(k,0),(k,k)])
    score = ((aa-ab)+(ba-bb))/2
    path = ((aa-ba)+(ab-bb))/2
    np.testing.assert_allclose(score+path,aa-bb,atol=1e-9)
    return dict(learned=aa,control=bb,learned_boxes_control_scores=ab,
                control_boxes_learned_scores=ba,total=aa-bb,on_learned=aa-ab,
                on_control=ba-bb,score=score,path=path,interaction=(aa-ab)-(ba-bb))


def main():
    check()
    ids, base, cross = load(len(ORDER))
    with (WORK/'size_gift/gift_clean.pkl').open('rb') as fp:
        d = pickle.load(fp)
    items = sorted(zip(d['paths'],d['results']),key=lambda t:Path(t[0]).name)
    n = len(ids)
    w = np.ones((1001,n),dtype='int32')
    w[1:] = np.random.default_rng(891).multinomial(n,[1/n]*n,1000)
    counts = w@np.stack([np.bincount(items[i][1][1]['labels'],minlength=7) for i in ids])
    valid = (counts>0).all(1)
    w,counts = w[valid],counts[valid]
    assert counts[0].sum()==4101
    data = {}
    with np.load(SOURCE/'ap.npz') as ref:
        np.testing.assert_array_equal(ref['ids'],ids)
        for r,m in [(i,i) for i in range(4)]+PAIRS:
            raw = base[:,r].copy()
            if r!=m:
                raw[:,:,:,4:] = cross[:,:,PAIRS.index((r,m))]
            data[r,m] = np.stack([metrics(raw[:,t],items,ids,w,counts) for t in range(3)])
            if r==m:
                key = NAMES[r] if r==0 else 'matched_'+NAMES[r]
                np.testing.assert_allclose(data[r,m][:,0],ref[key],atol=1e-7)
            print('boxes, memory, AP',r,m,data[r,m][:,0,:,0].mean(1).round(3),flush=True)
    np.savez(DEST/'stats.npz',ids=ids,metrics=METRICS,views=VIEWS,**{f'p{r}{m}':v for (r,m),v in data.items()})
    comparisons = {NAMES[k]:terms(data,k) for k in range(1,4)}
    comparisons['random_mean'] = {t:(comparisons[NAMES[2]][t]+comparisons[NAMES[3]][t])/2 for t in comparisons['svd']}
    target = DEST/'summary.csv'
    with target.with_suffix('.tmp').open('w',newline='') as fp:
        writer = csv.writer(fp)
        writer.writerow(['control','metric','term','view','value','lo','hi','loo_min','loo_max',*d['classes']])
        for control, rows in comparisons.items():
            for term,v in rows.items():
                for view,arr in zip((*VIEWS,'low-clean','defocus-clean'),[*v,v[1]-v[0],v[2]-v[0]]):
                    for metric,z in zip(METRICS,arr):
                        avg = z.mean(0)
                        loo = (z[:,0].sum()-z[:,0])/6
                        writer.writerow([control,metric,term,view,avg[0],*np.percentile(avg[1:],[2.5,97.5]),loo.min(),loo.max(),*z[:,0]])
    target.with_suffix('.tmp').replace(target)


if __name__ == '__main__':
    main()
