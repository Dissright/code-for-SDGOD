"""Class-presence checks using the cached final queries and VOC matches."""
import numpy as np
from quality_rank import OUT, PAIRS, inputs, integral, lib
from errors import label_detections


def image_metrics(x, gt, ignore, w):
    # Image-level continuous AP from the maximum of the 900 scores, no box selection.
    result = np.empty((2,7,len(w)))
    for c in range(7):
        pos = (gt[:,c]>0).astype('int32')
        for i,eligible in enumerate([np.ones(len(gt),bool), (pos>0)|(ignore[:,c]==0)]):
            take = np.flatnonzero(eligible)
            ordered = take[np.argsort(-x[take,:,c].max(1))]
            result[i,c] = integral(ordered,pos[ordered],w,pos)
    return result


def rank_metrics(boxes, source, rank, anns, gt, ignore, weights):
    # Independently reconstruct high-scoring detections. Take the top 300 score
    # values and classes from source, and assign each to its rank-matched box.
    n = len(anns)
    s = source.reshape(n,-1)
    top = np.argpartition(-s,299,axis=1)[:,:300]
    top = np.take_along_axis(top,np.argsort(-np.take_along_axis(s,top,1),axis=1),1)
    slots = np.argsort(-rank,axis=1,kind='stable')
    rows = [[] for _ in range(7)]
    for j,ann in enumerate(anns):
        dets = []
        for c in range(7):
            ix = top[j,top[j]%7==c]
            dets.append(np.column_stack([boxes[j,slots[j,:len(ix),c]],s[j,ix]]))
        for c,sc,tag,ngt in label_detections(ann,dets):
            rows[c].append((sc,tag,np.full(len(sc),j,'int32')))
    y = np.empty((3,7,len(weights)))
    for c,bucket in enumerate(rows):
        score,tag,idx = map(np.concatenate,zip(*bucket))
        ngt = np.ascontiguousarray(gt[:,c],'int32')
        for i,sel in enumerate([np.ones(len(idx),bool), (gt[idx,c]+ignore[idx,c])>0,gt[idx,c]>0]):
            sub = np.flatnonzero(sel)
            order = sub[np.argsort(-score[sub])]
            order = order[tag[order]!=6]
            tp = (tag[order]==0).astype('uint8')
            end = np.flatnonzero(tp)[-1]+1 if tp.any() else 0
            lib.voc_ap(idx[order[:end]],tp[:end],end,weights,ngt,n,len(weights),y[i,c])
    return y


def run():
    ids,base,cross,anns,gt,w = inputs()
    ignore = np.stack([np.bincount(a['labels_ignore'],minlength=7) for a in anns])
    for v in (2,0,1):
        cache = {}
        for k in (1,2,3):
            for r in (0,k):
                output = OUT/f'presence_v{v}_k{k}_r{r}.npz'
                if output.exists():
                    continue
                def scores(m):
                    return base[:,r,v,:,4:] if m==r else cross[:,v,PAIRS.index((r,m))]
                values = [scores(k),scores(0)]
                result = []
                for a,b in [(0,0),(0,1),(1,0),(1,1)]:
                    key=(r,(k,0)[a],(k,0)[b])
                    if key not in cache:
                        cache[key]=rank_metrics(base[:,r,v,:,:4],values[a],values[b],anns,gt,ignore,w)
                    result.append(cache[key])
                result = np.stack(result)
                ap = np.stack([image_metrics(x,gt,ignore,w) for x in values])
                x = ((result[2]-result[0])+(result[3]-result[1]))/2
                print(v,k,r,'across',x[:,:,0].mean(1).round(3),'image',np.diff(ap,axis=0)[0,:,:,0].mean(1).round(3),flush=True)
                tmp = output.with_suffix('.tmp.npz')
                np.savez(tmp,ids=ids,metrics=result,presence=ap)
                tmp.replace(output)

if __name__=='__main__':
    run()
