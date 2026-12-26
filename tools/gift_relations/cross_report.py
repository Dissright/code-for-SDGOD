"""Analyze decoder memory swaps with unchanged references and fixed query indices."""
import argparse
import csv
import pickle
from pathlib import Path
import numpy as np
from relations import WORK, ORDER, OUT, VIEWS
from detection import bootstrap, top300, iou

NAMES = ('00','AA','BB','AB','BA','0A','0B')
METRICS = ('score','margin','iou','cover','correct')


def effects(values):
    # First letter is reference source and second is memory source.
    baseline,aa,bb,ab,ba,oa,ob = values
    memory = ((ab-aa)+(bb-ba))/2
    reference = ((ba-aa)+(bb-ab))/2
    np.testing.assert_allclose(memory+reference,bb-aa,atol=1e-8,equal_nan=True)
    return {**dict(zip(NAMES,values)), 'BB-AA':bb-aa,'0B-0A':ob-oa,'AB-AA':ab-aa,'BB-BA':bb-ba,
            '0A-00':oa-baseline,'0B-00':ob-baseline,'memory':memory,'reference':reference,
            'interaction':bb-ba-ab+aa}


def diagnostic(raw,ann):
    labels = ann['labels']
    score = raw[:,:,4:]
    peak = score.max(2)
    ov = np.stack([iou(z[:,:4],ann['bboxes']) for z in raw])
    mode = np.arange(len(raw))
    for g,c in enumerate(labels):
        same = np.flatnonzero(labels==c)
        owned = same[ov[:,:,same].argmax(2)]==g
        valid = owned & (ov[:,:,g]>=.5)
        winner = np.where(valid,peak,-1).argmax(1)
        geometry = np.where(valid,ov[:,:,g],-1).argmax(1)
        def take(q):
            s = score[mode,q]
            margin = s[:,c]-np.delete(s,c,axis=1).max(1)
            return np.stack([s[:,c],margin,ov[mode,q,g],valid[mode,q],s.argmax(1)==c],axis=-1)
        # Query indices are comparable only for equal reference sets.
        # The baseline selects one index independently of both swap outcomes.
        fixed = take(winner[0])[[0,5,6]]
        by_iou = take(geometry[0])[[0,5,6]]
        reselect = take(winner)
        reselect[~valid.any(1)] = 0
        yield c,valid[0].any(),reselect,fixed,by_iou,ov[:,:,g].max(1)


def main(end,start=0,cache=OUT):
    assert 0<=start<end<=996 and start%8==0 and (end%8==0 or end==996)
    with (WORK/'size_gift/gift_clean.pkl').open('rb') as f:
        dump = pickle.load(f)
    items = sorted(zip(dump['paths'],dump['results']),key=lambda x:x[0].split('/')[-1])
    ids = ORDER[start:end]
    n = len(ids)
    parts,errors = [],[]
    for j in range(start,end,8):
        with np.load(cache/f'cross_{j:04d}.npz') as a:
            np.testing.assert_array_equal(a['idx'],ORDER[j:j+8])
            parts.append(a['raw'])
            errors.extend(a['errors'])
    raw = np.concatenate(parts)
    counts = np.stack([np.bincount(items[i][1][1]['labels'],minlength=7) for i in ids])
    print('images, GT per class, checks, max error',n,counts.sum(0),len(errors),np.max(errors))
    assert len(errors)==6*n and np.isfinite(raw).all()
    weights = np.ones((2001,n),dtype='int32')
    weights[1:] = np.random.default_rng(7341).multinomial(n,np.full(n,1/n),size=2000)
    path = OUT/(f'cross_report_{start}_{end}.csv' if start else f'cross_report_{end}.csv')
    with path.open('w',newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['view','selection','group','metric','contrast','n','estimate','lo','hi','draws'])
        for t,view in enumerate(VIEWS[1:3]):
            def save(selection,group,key,contrast,n,values):
                values = np.asarray(values)
                good = values[1:][np.isfinite(values[1:])]
                ci = np.percentile(good,[2.5,97.5]) if len(good) else [np.nan]*2
                writer.writerow([view,selection,group,key,contrast,n,values[0],*ci,len(good)])
                if group in ('all','macro') and contrast in ('0B-0A','BB-AA','memory','reference') and key in ('margin','ap','best_iou','score','iou'):
                    print(view,selection,key,contrast,n, np.round([values[0],*ci],3))
            samples = [(j,*s) for j,i in enumerate(ids) for s in diagnostic(raw[j,t],items[i][1][1])]
            images,labels,eligible,reselected,fixed,geometry,best = map(np.array,zip(*samples))
            assert len(images)==counts.sum()
            for subset,mask in [('all',labels>=0),('noncar',labels!=2),('car',labels==2)]:
                for sel,a in [('reselect',reselected),('fixed',fixed),('fixed_iou',geometry)]:
                    ok = mask if sel=='reselect' else mask&eligible
                    if not ok.any():
                        continue
                    w = weights[:,images[ok]].astype(float)
                    denom = w.sum(1,keepdims=True)
                    w /= np.where(denom>0,denom,np.nan)
                    x = 100*(w@a[ok].reshape(ok.sum(),-1)).reshape(len(w),-1,len(METRICS))
                    if sel=='reselect':
                        terms = effects(x.transpose(1,0,2))
                        for name,y in effects(100*(w@best[ok]).T).items():
                            save(sel,subset,'best_iou',name,ok.sum(),y)
                    else:
                        base,oa,ob = x.transpose(1,0,2)
                        terms = {'00':base,'0A':oa,'0B':ob,'0B-0A':ob-oa,'0A-00':oa-base,'0B-00':ob-base}
                    for name,y in terms.items():
                        for k,key in enumerate(METRICS):
                            save(sel,subset,key,name,ok.sum(),y[:,k])
            if (counts.sum(0)>0).all():
                ap = []
                present = weights@counts>0
                for k in range(7):
                    boxes = {i:top300(z) for i,z in zip(ids,raw[:,t,k])}
                    scores = bootstrap(boxes,items,ids,weights).T
                    ap.append(np.where(present,scores,np.nan))
                for name,y in effects(np.stack(ap)).items():
                    save('detector','macro','ap',name,n,y.mean(1))
                    for k,c in enumerate(dump['classes']):
                        save('detector',c,'ap',name,counts[:,k].sum(),y[:,k])
    print(path)


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--end',type=int,default=128)
    p.add_argument('--start',type=int,default=0)
    p.add_argument('--cache',type=Path,default=OUT)
    args = p.parse_args()
    main(args.end,args.start,args.cache)
