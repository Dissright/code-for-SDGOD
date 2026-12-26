"""Separate changes in the best available box from changes in the score-selected box."""
import csv
import numpy as np
from analyze import out

rows=[]
for model in ('base','gift'):
    data=dict(np.load(out/f'{model}_scores.npz'))
    gt=data['gt']
    fg=data['fg']
    n=len(data['images'])
    chosen=np.ones(n,bool)
    chosen[np.random.default_rng(20261129).choice(n,256,replace=False)]=False
    for vi,view in enumerate(('low_contrast','defocus'),1):
        for tag,band in [('32-48',gt[:,3]<48),('48-96',(gt[:,3]>=48)&(gt[:,3]<96)),('96+',gt[:,3]>=96)]:
            mask=chosen[gt[:,0].astype(int)]&(gt[:,2]==2)&band&np.isfinite(fg[:,[0,vi],1]).all(1)
            selected=fg[mask]
            score_iou=selected[:,[0,vi],1]
            best_iou=selected[:,[0,vi],3]
            gap=best_iou-score_iou
            assert np.all(gap>=0)
            values=np.column_stack((score_iou,best_iou,gap,np.diff(score_iou),np.diff(best_iou),np.diff(gap)))
            idx=gt[mask,0].astype(int)
            g=np.zeros((n,len(values[0])))
            np.add.at(g,idx,values)
            cnt=np.bincount(idx,minlength=n)
            ids=np.flatnonzero(chosen)
            w=np.random.default_rng(94317).multinomial(len(ids),np.full(len(ids),1/len(ids)),size=600)
            means=w@g[ids]/(w@cnt[ids])[:,None]
            row=dict(model=model,view=view,size=tag,n=int(mask.sum()))
            for k,key in enumerate(('score_clean','score_view','best_clean','best_view','gap_clean','gap_view','delta_selected','delta_best','delta_gap')):
                row[key]=values[:,k].mean()
                row[key+'_lo'],row[key+'_hi']=np.percentile(means[:,k],[2.5,97.5])
            rows.append(row)
            if model=='gift' and view=='defocus':
                print(tag,row['n'],*[round(row[k],4) for k in ('score_clean','score_view','best_clean','best_view','delta_gap','delta_gap_lo','delta_gap_hi')])
with (out/'box_quality.csv').open('w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
