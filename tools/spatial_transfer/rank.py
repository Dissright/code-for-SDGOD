"""Independent unshifted detections vs a fixed panel of other-image false positives."""
import pickle
from pathlib import Path

import numpy as np
import torch

from spec import WORK, ORDER, OUT


def assign(pred, ann):
    # Reproduce VOC's unique TP, duplicate and ignored-box rules on the top 300.
    scores, k = torch.from_numpy(pred[:,4:].copy()).flatten().topk(300)
    scores, k = scores.numpy(), k.numpy()
    b, c = pred[k//7,:4], k%7
    boxes = np.concatenate([ann['bboxes'],ann['bboxes_ignore']])
    labels = np.concatenate([ann['labels'],ann['labels_ignore']])
    n = len(ann['labels'])
    chosen = np.full(len(scores),-1)
    if len(boxes):
        wh = np.maximum(0,np.minimum(b[:,None,2:],boxes[None,:,2:])-
                        np.maximum(b[:,None,:2],boxes[None,:,:2])+1)
        inter = wh.prod(2)
        def area(x):
            return (x[:,2:]-x[:,:2]+1).prod(1)
        ov = inter/np.maximum(area(b)[:,None]+area(boxes)[None,:]-inter,1e-9)
        ov[c[:,None]!=labels[None,:]] = 0
        match = ov.argmax(1)
        ok = ov.max(1)>=.5
        chosen[ok & (match>=n)] = -2
        valid = np.flatnonzero(ok & (match<n))
        _, ix = np.unique(match[valid],return_index=True)
        chosen[valid[ix]] = match[valid[ix]]
    tp, fp = np.zeros(n), np.zeros(7)
    tp[chosen[chosen>=0]] = scores[chosen>=0]
    np.maximum.at(fp,c[chosen==-1],scores[chosen==-1])
    return tp, fp, scores, c, chosen


def compute():
    torch.set_num_threads(1)
    with (WORK/'size_gift/gift_clean.pkl').open('rb') as fp:
        d = pickle.load(fp)
    items = sorted(zip(d['paths'],d['results']),key=lambda x:Path(x[0]).name)
    ann = [item[1][1] for item in items]
    start = np.cumsum([0]+[len(a['labels']) for a in ann])
    owner = np.repeat(np.arange(len(ann)),np.diff(start))
    label = np.concatenate([a['labels'] for a in ann])
    gift = np.load(WORK/'paired_ranking/gift.npy',mmap_mode='r')
    off = np.empty_like(gift)
    first = np.sort(np.random.default_rng(20261129).choice(len(items),256,replace=False))
    order = np.r_[first,np.setdiff1d(np.arange(len(items)),first)]
    for j in range(0,len(items),16):
        with np.load(WORK/f'gift_transfer/part_{j:04d}.npz') as part:
            np.testing.assert_array_equal(part['idx'],order[j:j+16])
            off[part['idx']] = part['raw'][:,0]
    top = np.zeros((len(owner),3,2))
    win = np.zeros_like(top)
    rivals = np.zeros((len(items),3,2,7))
    for m, (name,raw) in enumerate([('off',off),('gift',gift)]):
        with np.load(WORK/f'gift_transfer/{name}.npz') as f:
            expected = f['integral']
        for v, col in enumerate([0,2,1]):
            bucket = []
            for i, a in enumerate(ann):
                tp, fp, score, c, match = assign(raw[i,col],a)
                top[start[i]:start[i+1],v,m] = tp
                rivals[i,v,m] = fp
                bucket.append((score,c,match))
            score,c,match = map(np.concatenate,zip(*bucket))
            check = []
            for cls in range(7):
                use = (c==cls)&(match!=-2)
                pos = match[use][np.argsort(-score[use])]>=0
                prec = pos.cumsum()/np.arange(1,len(pos)+1)
                check.append(100*np.maximum.accumulate(prec[::-1])[::-1][pos].sum()/(label==cls).sum())
                # Frozen reference panel: each image contributes at most one FP per class.
                # With no qualifying TP, never count a win, even against an empty image.
                subset = label==cls
                panel = ORDER[:384]
                f = rivals[panel,v,m,cls]
                s = top[subset,v,m,None]
                ok = (f[None,:]>0)&(owner[subset,None]!=panel[None,:])
                assert ok.any(1).all()
                win[subset,v,m] = (((s>f)+.5*(s==f))*ok).sum(1)/ok.sum(1)
            print(name,col,'continuous AP50',round(np.mean(check),4),'max diff',np.max(abs(check-expected[col])),flush=True)
            np.testing.assert_allclose(check,expected[col],atol=.005,rtol=0)
    tmp = OUT/'ranks.tmp.npz'
    np.savez(tmp,start=start,owner=owner,label=label,top=top,win=win,panel=ORDER[:384],rivals=rivals)
    tmp.replace(OUT/'ranks.npz')


if __name__=='__main__':
    compute()
