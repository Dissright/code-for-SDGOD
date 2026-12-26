"""Check how the IoU filter changes the car population for GIFT alone."""
import csv
import numpy as np
from analyze import out,risks

data=dict(np.load(out/'gift_scores.npz'))
gt=data['gt']
chosen=np.ones(len(data['images']),bool)
chosen[np.random.default_rng(20261129).choice(len(chosen),256,replace=False)]=False
ids=np.flatnonzero(chosen)
weights=np.zeros((601,len(chosen)),np.int32)
weights[0,ids]=1
weights[1:,ids]=np.random.default_rng(94317).multinomial(len(ids),np.full(len(ids),1/len(ids)),size=600)
rows=[]
for vi,view in enumerate(('low_contrast','defocus'),1):
    scores=data['fg'][:,[0,vi],0]
    quality=data['fg'][:,[0,vi],1]
    neg=data['bg'][:,[0,vi],:].transpose(0,2,1)
    for name,band in [('32-48',(gt[:,3]>=32)&(gt[:,3]<48)),('48-96',(gt[:,3]>=48)&(gt[:,3]<96)),('96+',gt[:,3]>=96)]:
        all_gt=chosen[gt[:,0].astype(int)] & (gt[:,2]==2) & band
        both=np.isfinite(quality).all(1) & all_gt
        clean_only=all_gt & np.isfinite(quality[:,0]) & ~np.isfinite(quality[:,1])
        for bound in (.05,.10,1.):
            mask=both & (np.abs(quality[:,0]-quality[:,1])<=bound)
            clean,_,_,changed=np.concatenate([risks(gt,scores,neg,mask,chosen,w) for w in np.array_split(weights,16)],axis=1)
            a,b=clean[0],changed[0]
            lo,hi=np.percentile((changed-clean)[1:],[2.5,97.5])
            rows.append(dict(view=view,size=name,iou_tolerance=bound,gt=int(all_gt.sum()),
                             covered_both=int(both.sum()),clean_only=int(clean_only.sum()),used=int(mask.sum()),
                             clean_error=a,changed_error=b,delta_pp=b-a,lower=lo,upper=hi,
                             iou_decreased_over_005=int(np.sum(both &(quality[:,1]<quality[:,0]-.05))),
                             iou_increased_over_005=int(np.sum(both &(quality[:,1]>quality[:,0]+.05)))))
with (out/'gift_only_sensitivity.csv').open('w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
for r in rows:
    if r['size']=='32-48' and r['view']=='defocus':
        print(r)
