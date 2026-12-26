"""Separate order within a target, order within an image, and scores across images.

All interventions reuse identical spatial paths. No model is loaded. The unit of
resampling is the image, with identical draws for every score source and path.
"""
import pickle
from math import comb
from pathlib import Path
import numpy as np
import torch
from fixed_report import DEST, WORK, ORDER, PAIRS, NAMES, VIEWS, load
from errors import overlap
from ap_stats import lib
from integral import integral

OUT = DEST/'quality'
FACTORS = ('local','between','across')
QUALITY = ('selected_iou','pass50','pass75','rank_auc','best_iou','any50','any75')


def assign(boxes, ann):
    """Assign each (box,class) to the nearest same-class GT, including ignored GTs."""
    gt = np.concatenate((ann['bboxes'],ann['bboxes_ignore']))
    label = np.concatenate((ann['labels'],ann['labels_ignore']))
    ov = overlap(boxes,gt)
    gt_count = len(ann['labels'])
    valid, ignore = [], np.zeros((len(boxes),7),bool)
    for c in np.unique(label):
        same = np.flatnonzero(label==c)
        nearest = same[ov[:,same].argmax(1)]
        iou = ov[np.arange(len(boxes)),nearest]
        ignore[:,c] = (nearest>=gt_count)&(iou>=.5)
        for g in same[same<gt_count]:
            indices = np.flatnonzero((nearest==g)&(iou>=.1))
            valid.append((c,indices,iou[indices]))
    return valid,ignore


def orders(scores):
    # Per image and class, 900 descending scores, with the actual detector top-300
    # query/class pairs first. Only a tie at the cutoff can affect this ordering.
    n = len(scores)
    flat = torch.from_numpy(np.ascontiguousarray(scores)).reshape(n,-1)
    keep = flat.topk(300,dim=1).indices.numpy()
    perm = np.argsort(-scores,axis=1,kind='stable')
    for i in range(n):
        for c in range(7):
            taken = keep[i,keep[i]%7==c]//7
            p = perm[i,:,c]
            if not np.array_equal(taken,p[:len(taken)]):
                skip = np.zeros(len(p),bool)
                skip[taken] = True
                p[:] = np.concatenate([taken,p[~skip[p]]])
    sorted_scores = np.take_along_axis(scores,perm,axis=1)
    assert (np.diff(sorted_scores,axis=1)<=0).all()
    budget = np.stack([(keep%7==k).sum(1) for k in range(7)],1)
    return np.argsort(perm,axis=1),sorted_scores,budget


def local_metrics(iou,order):
    # Average over objects rather than over all pairs. Only IoU gaps >= 0.10
    # enter the pair comparison. Ties are broken by the detector ordering.
    best = iou.max(initial=0)
    selected = iou[order[0]] if len(order) else 0.
    a,b = np.nonzero(iou[:,None]-iou[None,:]>=.10)
    inv = np.argsort(order)
    auc = (inv[a]<inv[b]).mean() if len(a) else np.nan
    return [selected,selected>=.5,selected>=.75,auc,best,best>=.5,best>=.75]


def local_table(groups,ignore,ranks):
    # tags [within-image order, within-target order, image, rank, class].
    # At a given rank, preserve which GT group the slot belongs to. Only the
    # first IoU>=.5 candidate inside each valid group counts as a true positive.
    n, nq, nc = ignore.shape
    tags = np.zeros((2,2,n,nq,nc),'int8')
    i,q,c = np.nonzero(ignore)
    for b in (0,1):
        tags[b,:,i,ranks[b][i,q,c],c] = -1
    counts = np.zeros((n,7,len(QUALITY)))
    sums = np.zeros((n,7,2,len(QUALITY)))
    for i,targets in enumerate(groups):
        for c,idx,ov in targets:
            slot = [r[i,idx,c] for r in ranks]
            order = [s.argsort() for s in slot]
            val = np.array([local_metrics(ov,o) for o in order])
            assert np.array_equal(np.isnan(val[0]),np.isnan(val[1]))
            counts[i,c] += np.isfinite(val[0])
            sums[i,c] += np.nan_to_num(val)
            if not (ov>=.5).any():
                continue
            for local in (0,1):
                first = (ov[order[local]]>=.5).argmax()
                for b in (0,1):
                    target = slot[b][order[b][first]]
                    assert tags[b,local,i,target,c]==0
                    tags[b,local,i,target,c] = 1
    return tags,counts,sums


def evaluate(tags,values,budget,weights,gt,full=False):
    # One score vector per image/class. Changing this factor also changes how
    # many slots per class pass top-300. Full-list AP removes the budget effect.
    w = weights[:1] if full else weights
    out = np.empty((8,2,7,len(w)))
    for across in range(2):
        for c in range(7):
            scores = values[across][:,:,c]
            keep = np.arange(scores.shape[1])[None,:]<budget[across][:,c,None]
            if full:
                keep.fill(True)
            img,rank = np.nonzero(keep)
            order = np.argsort(-scores[img,rank])
            img,rank = img[order].astype('int32'),rank[order]
            ng = np.ascontiguousarray(gt[:,c],dtype='int32')
            for between in range(2):
                for local in range(2):
                    mask = 4*across+2*between+local
                    t = tags[between,local,img,rank,c]
                    last = np.flatnonzero(t==1)
                    limit = last[-1]+1 if len(last) else 0
                    eligible = t[:limit]>=0
                    ids = img[:limit][eligible]
                    tp = t[:limit][eligible].astype('uint8')
                    lib.voc_ap(ids,tp,len(tp),w,ng,len(ng),len(w),out[mask,0,c])
                    out[mask,1,c] = integral(ids,tp,w,ng)
    return out


def split(table):
    total = table[7]-table[0]
    parts = {}
    for bit,name in zip((1,2,4),FACTORS):
        parts[name] = sum((table[m|bit]-table[m])/(3*comb(2,bin(m).count('1')))
                          for m in range(8) if not (m&bit))
    np.testing.assert_allclose(sum(parts.values()),total,atol=1e-8)
    return dict(total=total,**parts,within=parts['local']+parts['between'],
                local_first=table[1]-table[0],local_last=table[7]-table[6])


def run_pair(boxes,control,learned,anns,w,gt):
    groups,ignore = zip(*(assign(x,a) for x,a in zip(boxes,anns)))
    ranks,values,budget = zip(orders(control),orders(learned))
    tags,cnt,sums = local_table(groups,np.stack(ignore),ranks)
    np.testing.assert_array_equal(cnt[:,:,0],gt)
    n = len(anns)
    denom = (w@cnt.reshape(n,-1)).reshape(len(w),7,-1)
    numer = (w@sums.reshape(n,-1)).reshape(len(w),7,2,-1)
    quality = 100*numer/np.where(denom>0,denom,np.nan)[:,:,None,:]
    data = evaluate(tags,values,budget,w,gt)
    full = evaluate(tags,values,budget,w,gt,full=True)
    return data,full,quality.transpose(2,3,1,0),denom[0]


def inputs():
    """Shared image order, ground truth and paired image resamples for all checks."""
    OUT.mkdir(exist_ok=True)
    ids,base,cross = load(len(ORDER))
    with (WORK/'size_gift/gift_clean.pkl').open('rb') as fp:
        dump = pickle.load(fp)
    items = sorted(zip(dump['paths'],dump['results']),key=lambda t:Path(t[0]).name)
    anns = [items[i][1][1] for i in ids]
    gt = np.stack([np.bincount(a['labels'],minlength=7) for a in anns])
    w = np.ones((1001,len(ids)),'int32')
    w[1:] = np.random.default_rng(891).multinomial(len(ids),[1/len(ids)]*len(ids),1000)
    w = w[(w@gt>0).all(1)]
    assert gt.sum()==4101 and w.shape==(1001,612)
    return ids,base,cross,anns,gt,w


def run():
    ids,base,cross,anns,gt,w = inputs()
    with np.load(DEST/'stats.npz') as ref:
        np.testing.assert_array_equal(ids,ref['ids'])
        for v in (2,0,1):
            for k in (1,2,3):
                for r in (0,k):
                    dest = OUT/f'v{v}_k{k}_r{r}.npz'
                    def scores(m):
                        return base[:,r,v,:,4:] if m==r else cross[:,v,PAIRS.index((r,m))]
                    if not dest.exists():
                        table,full,quality,count = run_pair(base[:,r,v,:,:4],scores(k),scores(0),anns,w,gt)
                    else:
                        with np.load(dest) as z:
                            np.testing.assert_array_equal(z['ids'],ids)
                            table,full,quality,count = (z[key] for key in ('table','full','quality','count'))
                    for m,index in ((k,0),(0,7)):
                        np.testing.assert_allclose(table[index],ref[f'p{r}{m}'][v,:2],atol=1e-7,rtol=0)
                    terms = split(table)
                    print(v,k,r,'AP',*[round(t[0,:,0].mean(),3) for t in list(terms.values())[:4]],
                          'unlimited',round(split(full)['total'][0,:,0].mean(),3),
                          'quality',np.round((quality[1]-quality[0])[:,:,0].mean(1),3),flush=True)
                    if not dest.exists():
                        tmp = dest.with_suffix('.tmp.npz')
                        np.savez(tmp,ids=ids,table=table,full=full,quality=quality,count=count)
                        tmp.replace(dest)


if __name__=='__main__':
    run()
