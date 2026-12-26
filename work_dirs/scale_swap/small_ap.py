"""VOC scale-range AP50 for the 32–48 px car subset, using the repository matcher."""
import pickle
import sys

import numpy as np
from summarize import out,samples,write,levels,shapley
from ap_stats import lib
sys.path.insert(0,str(out.parents[1]))
from mmdet.evaluation.functional.mean_ap import tpfp_default

def main(model):
    with (out.parent/'size_gift/gift_clean.pkl').open('rb') as f:
        dump=pickle.load(f)
    items=sorted(zip(dump['paths'],dump['results']),key=lambda row:row[0].split('/')[-1])
    preds=[np.load(out/f'{model}_{s}_pred.npy',mmap_mode='r') for s in range(2)]
    rows=[]
    masks=[]
    for split in ('main740','repeat256'):
        idx=samples(split,len(items))
        weights=np.ones((401,len(idx)),dtype='int32')
        weights[1:]=np.random.default_rng(891).multinomial(len(idx),np.full(len(idx),1/len(idx)),size=len(weights)-1)
        boot=np.empty((len(weights),16))
        for mask in range(16):
            scores=[];types=[];im=[];ng=[]
            for j,i in enumerate(idx):
                ann=items[i][1][1]
                gt=ann['bboxes'][ann['labels']==2]
                ignore=ann['bboxes_ignore'][ann['labels_ignore']==2]
                q=preds[i%2][i//2,mask]
                det=q[q[:,5]==2,:5]
                tp,fp=tpfp_default(det,gt,ignore,.5,[(32**2,48**2)],True)
                scores.append(det[:,4])
                types.append(np.where(tp[0],1,np.where(fp[0],0,2)).astype('uint8'))
                im.append(np.full(len(det),j,dtype='int32'))
                area=(gt[:,2:]-gt[:,:2]+1).prod(1)
                ng.append(np.count_nonzero((area>=32**2)&(area<48**2)))
            order=np.argsort(-np.concatenate(scores))
            typ=np.concatenate(types)[order];valid=typ!=2
            images=np.concatenate(im)[order][valid]
            gt_counts=np.array(ng,'int32')
            ap=np.empty(len(weights))
            lib.voc_ap(images,typ[valid],len(images),weights,gt_counts,len(idx),len(ap),ap)
            boot[:,mask]=ap
            masks.append(dict(model=model,split=split,mask=mask,car_32_48_ap=ap[0],gt=int(gt_counts.sum())))
        phi=shapley(boot)
        for k,level in enumerate(levels):
            for effect,v in [('restore_one',boot[:,1<<k]-boot[:,0]),('remove_one',boot[:,15]-boot[:,15^(1<<k)]),('shapley',phi[:,k])]:
                lo,hi=np.percentile(v[1:],[2.5,97.5])
                rows.append(dict(model=model,split=split,block=level,effect=effect,gain=v[0],lo=lo,hi=hi))
    write(model+'_small_car_ap.csv',masks)
    write(model+'_small_car_ap_effects.csv',rows)
if __name__=='__main__':
    main(sys.argv[1])
