"""Fixed-order concordance between a true detection and a different image's strongest FP."""
import numpy as np
from quality_rank import OUT, PAIRS, inputs, assign, orders


def compare(values, truth, negative, present, weights):
    # Rows are true detections, columns are distinct possible distractor images.
    # Equal scores count half. Give every pair the product of the image weights.
    img,rank = truth
    other = np.flatnonzero(present)
    idx,inv = np.unique(img,return_inverse=True)
    assert len(other)>1 and np.isin(idx,other).all()
    own = img[:,None]==other[None,:]
    counts = np.bincount(inv)
    # For every positive image exclude all bootstrap copies of itself.
    denom = (weights[:,idx]*(weights[:,other].sum(1,keepdims=True)-weights[:,idx])) @ counts
    assert denom.min()>0
    wins = []
    for x in values:
        a = x[img,rank,None]
        b = x[other,negative[other]][None,:]
        per_tp = (a>b).astype(float)+.5*(a==b)
        per_tp[own] = 0
        by_image = np.add.reduceat(per_tp,np.r_[0,np.cumsum(counts)[:-1]],axis=0)
        numer = ((weights[:,idx] @ by_image)*weights[:,other]).sum(1)
        assert 0 <= numer.min() and (numer<=denom).all()
        np.testing.assert_allclose(numer[0]/denom[0],per_tp[~own].mean())
        wins.append(100*numer/denom)
    return np.stack(wins)


def run_pair(boxes, sources, anns, weights, gt):
    groups,ignore = zip(*(assign(x,a) for x,a in zip(boxes,anns)))
    ranks,vals,_ = zip(*(orders(x) for x in sources))
    result = np.empty((2,2,7,len(weights)))
    i,q,c = np.nonzero(np.stack(ignore))
    for j,r in enumerate(ranks):
        tags = np.zeros_like(r,dtype='int8')
        tags[i,r[i,q,c],c] = -1
        for u,targets in enumerate(groups):
            for cls,idx,iou in targets:
                matched = idx[iou>=.5]
                if len(matched):
                    tags[u,r[u,matched,cls].min(),cls] = 1
        assert ((tags==1).sum(1)<=gt).all()
        for cls in range(7):
            t = tags[:,:,cls]
            assert (t==0).any(1).all()
            result[j,:,cls] = compare([x[:,:,cls] for x in vals],np.nonzero(t==1),
                                      (t==0).argmax(1),gt[:,cls]>0,weights)
    return result


def run():
    ids,base,cross,anns,gt,w = inputs()
    print('positive images', (gt>0).sum(0), 'ignore',sum(len(a['labels_ignore']) for a in anns))
    for v in (2,0,1):
        for k in (1,2,3):
            for r in (0,k):
                output = OUT/f'pair_v{v}_k{k}_r{r}.npz'
                if output.exists():
                    continue
                def scores(m):
                    return base[:,r,v,:,4:] if m==r else cross[:,v,PAIRS.index((r,m))]
                res = run_pair(base[:,r,v,:,:4],[scores(k),scores(0)],anns,w,gt)
                print(v,k,r,res[:,:,:,0].mean(2).round(3),flush=True)
                tmp = output.with_suffix('.tmp.npz')
                np.savez(tmp,ids=ids,wins=res)
                tmp.replace(output)


if __name__=='__main__':
    run()
