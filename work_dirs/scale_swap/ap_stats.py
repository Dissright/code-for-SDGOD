"""AP50 and effects of feature scale, paired across all inputs and images."""
import ctypes
import pickle
import sys
from collections import defaultdict

import numpy as np
from summarize import out,levels,samples,shapley,write
sys.path.insert(0,str(out.parent/'query_stages'))
from errors import label_detections,ap

lib=ctypes.CDLL(str(out.parents[2]/'tmp/gift_probe_cache/voc_scale_swap.so'))
cint=ctypes.c_int32
def array_type(dtype):
    return np.ctypeslib.ndpointer(dtype,flags='C_CONTIGUOUS')
lib.voc_ap.argtypes=[array_type('int32'),array_type('uint8'),cint,array_type('int32'),
                     array_type('int32'),cint,cint,array_type('float64')]
lib.voc_ap.restype=None


def bootstrap(boxes,items,idx,weights):
    groups=defaultdict(lambda:[[],[],[],[]])
    for image_id,full_id in enumerate(idx):
        q=boxes[full_id]
        ann=items[full_id][1][1]
        dets=[q[q[:,5]==c,:5] for c in range(7)]
        for c,s,t,n in label_detections(ann,dets):
            valid=t!=6
            sc,typ,im,ng=groups[c]
            sc.append(s);typ.append(t);im.append(np.full(len(t),image_id,'int32'));ng.append(n)
    result=np.empty((7,len(weights)),dtype=float)
    for c,(sc,typ,im,ng) in groups.items():
        order=np.argsort(-np.concatenate(sc))
        tags=np.concatenate(typ)[order]
        valid=tags!=6
        tp=np.ascontiguousarray(tags[valid]==0,dtype='uint8')
        ids=np.ascontiguousarray(np.concatenate(im)[order][valid])
        gt=np.array(ng,'int32')
        lib.voc_ap(ids,tp,len(tp),weights,gt,len(idx),len(weights),result[c])
        expected=ap(tp==1,gt.sum())
        np.testing.assert_allclose(expected,result[c,0],atol=.00005)
    return result


def main(model):
    with (out.parent/'size_gift/gift_clean.pkl').open('rb') as f:
        dump=pickle.load(f)
    items=sorted(zip(dump['paths'],dump['results']),key=lambda row:row[0].split('/')[-1])
    n=len(items)
    preds=[np.load(out/f'{model}_{s}_pred.npy',mmap_mode='r') for s in range(2)]
    rows=[];effects=[];pairwise=[]
    for split in ('main740','repeat256'):
        idx=samples(split,n)
        weights=np.ones((401,len(idx)),dtype='int32')
        weights[1:]=np.random.default_rng(891).multinomial(len(idx),np.full(len(idx),1/len(idx)),size=len(weights)-1)
        all_ap=np.empty((7,len(weights),16))
        for mask in range(16):
            # Match the original image order for deterministic score-tie handling.
            boxes=[preds[i%2][i//2,mask] for i in range(n)]
            all_ap[:,:,mask]=bootstrap(boxes,items,idx,weights)
        np.save(out/f'{model}_{split}_ap_bootstrap.npy',all_ap)
        for c,metric in enumerate(list(dump['classes'])+['macro']):
            score=all_ap[c] if c<7 else np.nanmean(all_ap,axis=0)
            phi=shapley(score)
            for mask in range(16):
                rows.append(dict(model=model,split=split,category=metric,mask=mask,ap=score[0,mask]))
            for j,level in enumerate(levels):
                for effect,val in [('restore_one',score[:,1<<j]-score[:,0]),('remove_one',score[:,15]-score[:,15^(1<<j)]),('shapley',phi[:,j])]:
                    lo,hi=np.nanpercentile(val[1:],[2.5,97.5])
                    effects.append(dict(model=model,split=split,category=metric,block=level,effect=effect,gain=val[0],lo=lo,hi=hi))
                if metric=='macro':
                    for k in range(j+1,4):
                        d=phi[:,j]-phi[:,k]
                        lo,hi=np.percentile(d[1:],[2.5,97.5])
                        pairwise.append(dict(model=model,split=split,block_a=level,block_b=levels[k],diff=d[0],lo=lo,hi=hi))
        print('completed AP',model,split,flush=True)
    write(model+'_ap.csv',rows);write(model+'_ap_effects.csv',effects);write(model+'_ap_contrasts.csv',pairwise)

if __name__=='__main__':
    main(sys.argv[1])
