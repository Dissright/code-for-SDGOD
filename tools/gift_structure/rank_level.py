"""Exchange the level of the sorted class logits while preserving all within-class gaps."""
import numpy as np
from quality_rank import (OUT, PAIRS, inputs, assign, orders, local_table,
                          lib, integral)

ANCHORS = (1, 5, 20)


def measure(scores, tags, budget, weights, gt):
    # Immutable class order. The top-300 allocation stays with the gap source.
    n = len(gt)
    result = np.empty((2,2,7,len(weights)))
    for c in range(7):
        i,r = np.nonzero(np.arange(scores.shape[1]) < budget[:,c,None])
        perm = np.argsort(-scores[i,r,c])
        i,r = i[perm].astype('int32'),r[perm]
        ng = np.ascontiguousarray(gt[:,c],dtype='int32')
        for b in (0,1):
            t = tags[b,b,i,r,c]
            true = np.flatnonzero(t==1)
            end = true[-1]+1 if len(true) else 0
            keep = t[:end]>=0
            ids = i[:end][keep]
            tp = t[:end][keep].astype('uint8')
            lib.voc_ap(ids,tp,len(tp),weights,ng,n,len(weights),result[b,0,c])
            result[b,1,c] = integral(ids,tp,weights,ng)
    return result


def run_pair(boxes, sources, anns, w, gt, ref):
    groups,ignore = zip(*(assign(x,a) for x,a in zip(boxes,anns)))
    ranks,vals,budgets = zip(*(orders(x) for x in sources))
    tags,cnt,_ = local_table(groups,np.stack(ignore),ranks)
    np.testing.assert_array_equal(cnt[:,:,0],gt)
    scores = np.stack(vals).astype('float64')
    assert scores.min()>0 and scores.max()<1
    logits = np.log(scores)-np.log1p(-scores)
    base = ref[[0,3,4,7]].reshape(2,2,2,7,len(w))
    for b in (0,1):
        np.testing.assert_array_equal(measure(vals[b],tags,budgets[b],w,gt),base[b])
    # Average over the two complete within-image permutations. Split the score
    # component symmetrically between a logit level and the remaining changes.
    total = (base[1]-base[0]).mean(0)
    result = {'scores':total}
    for k in ANCHORS:
        levels = logits[:,:,:k].mean(2,keepdims=True)
        mixed = []
        for b in (0,1):
            shifted = logits[b] + (levels[1-b]-levels[b])
            assert (np.diff(shifted,axis=1)<=0).all()
            mixed.append(measure(shifted,tags,budgets[b],w,gt))
        level = ((mixed[0]-base[0])+(base[1]-mixed[1])).mean(0)/2
        result[f'level{k}'] = level
        result[f'gaps{k}'] = total-level
        result[f'level{k}_first'] = (mixed[0]-base[0]).mean(0)
        result[f'level{k}_last'] = (base[1]-mixed[1]).mean(0)
    return result


def run():
    ids,base,cross,anns,gt,w = inputs()
    for v in (2,0,1):
        for k in (1,2,3):
            for r in (0,k):
                key = f'v{v}_k{k}_r{r}.npz'
                output = OUT/('level_'+key)
                if output.exists():
                    continue
                def scores(m):
                    return base[:,r,v,:,4:] if m==r else cross[:,v,PAIRS.index((r,m))]
                with np.load(OUT/key) as z:
                    np.testing.assert_array_equal(z['ids'],ids)
                    res = run_pair(base[:,r,v,:,:4],[scores(k),scores(0)],anns,w,gt,z['table'])
                print(key,{m:round(x[0,:,0].mean(),3) for m,x in res.items()},flush=True)
                tmp = output.with_suffix('.tmp.npz')
                np.savez(tmp,ids=ids,**res)
                tmp.replace(output)


if __name__=='__main__':
    run()
