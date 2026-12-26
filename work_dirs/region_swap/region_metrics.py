"""Paired geometry and anchor detection, with image-level confidence intervals."""
import csv
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

from regions import out,root,samples
sys.path.insert(0,str(out.parent/'paired_geometry'))
from analyze import params,iou
sys.path.insert(0,str(out.parent/'query_stages'))
from errors import label_detections,ap

CONDITIONS=(('interior','edge','near_background','remote'),('local','remote'))

def save(name,rows):
    with (out/(name+'.csv')).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0])
        w.writeheader();w.writerows(rows)

def predictions(model,idx):
    boxes=np.full((len(idx),6,4),np.nan)
    dets=np.full((len(idx),6,300,6),np.nan,dtype='float32')
    amp=np.full((len(idx),6),np.nan)
    whole=idx[:,:2].astype(int)
    for shard in (0,1):
        r=np.load(out/f'{model}_{shard}.npz')
        ids=r['indices']
        b=np.load(root/f'work_dirs/scale_swap/{model}_{shard}.npz')
        p=np.load(root/f'work_dirs/scale_swap/{model}_{shard}_pred.npy',mmap_mode='r')
        order={tuple(k):j for j,k in enumerate(b['ids'])}
        ref=np.array([order[tuple(k)] for k in whole[ids]])
        boxes[ids,:2]=b['boxes'][ref][:,[0,4],1]
        boxes[ids,2:]=r['boxes']
        dets[ids,:2]=p[whole[ids,0]//2][:,[0,4]]
        dets[ids,2:]=r['detections']
        amp[ids,2:]=r['readings'][:,:,0]
    return boxes,dets,amp

def make_ci(x,w):
    y=(w@x)/w.sum(1)
    return [y[0],*np.percentile(y[1:],[2.5,97.5])]

def geometry(index,gt,model,boxes,dets,amp):
    truth=params(gt)
    p=params(boxes)
    ov=iou(p,truth[:,None,:])
    error=np.linalg.norm((p[:,:,:2]-truth[:,None,:2])/truth[:,None,2:],axis=2)
    pixel=np.linalg.norm(p[:,:,:2]-truth[:,None,:2],axis=2)
    paired_iou=iou(params(dets[:,:,:,:4]),truth[:,None,None,:])
    valid=(paired_iou>=.5)&(dets[:,:,:,5]==index[:,None,None,3])
    coverage=valid.any(2).astype(float)
    hit_score=np.where(valid,dets[:,:,:,4],0).max(2)
    n=len(samples())
    older=np.zeros(n,dtype=bool)
    older[np.random.default_rng(20261129).choice(n,256,replace=False)]=True
    summary=[];pairs=[];amplitude=[]
    metrics={'iou':ov,'center_norm':-error,'center_px':-pixel,
             'top300_hit':coverage,'top300_score':hit_score}
    for split,mask in [('main740',~older),('repeat256',older)]:
        for group,selection in [('separable',index[:,2]==0),
                                ('separable_car',(index[:,2]==0)&(index[:,3]==2)),
                                ('small_car',index[:,2]==1)]:
            sel=mask[index[:,0].astype(int)]&selection
            nsel=int(sel.sum())
            assert len(np.unique(index[sel,0]))==nsel
            w=np.ones((1601,nsel))
            w[1:]=np.random.default_rng(9234).multinomial(nsel,np.full(nsel,1/nsel),size=1600)
            names=('blur','full_L15',*CONDITIONS[group=='small_car'])
            for key,arr in metrics.items():
                a=arr[sel,:len(names)]
                for k,name in enumerate(names):
                    est,lo,hi=make_ci(a[:,k]-a[:,0],w)
                    summary.append(dict(model=model,split=split,group=group,n=nsel,
                                        metric=key,cond=name,mean=a[:,k].mean(),delta=est,lo=lo,hi=hi,
                                        rms=amp[sel,k].mean() if k>=2 else ''))
                for k in range(2,len(names)):
                    for v in range(k+1,len(names)):
                        est,lo,hi=make_ci(a[:,k]-a[:,v],w)
                        pairs.append(dict(model=model,split=split,group=group,n=nsel,
                                          metric=key,a=names[k],b=names[v],delta=est,lo=lo,hi=hi))
            # Descriptive sensitivity on pairs with feature changes of similar magnitude.
            if split=='main740':
                compare=[(2,3),(3,4),(3,5)] if group!='small_car' else [(2,3)]
                for k,v in compare:
                    aa,bb=amp[sel,k],amp[sel,v]
                    for tolerance in (.1,.2):
                        keep=np.abs(np.log(np.maximum(aa,1e-8)/np.maximum(bb,1e-8)))<=np.log1p(tolerance)
                        nn=keep.sum()
                        if nn==0:
                            continue
                        fit=np.ones((1601,nn))
                        fit[1:]=np.random.default_rng(9234).multinomial(nn,np.full(nn,1/nn),size=1600)
                        for key in ('iou','center_norm'):
                            a=metrics[key][sel]
                            est,lo,hi=make_ci(a[keep,k]-a[keep,v],fit)
                            amplitude.append(dict(model=model,group=group,n=nn,tolerance=tolerance,
                                                  metric=key,a=names[k],b=names[v],delta=est,lo=lo,hi=hi))
    return summary,pairs,amplitude

def eval_ap(index,model,det,items):
    # One intervention per image and scheme; AP includes all ordinary GT in those images.
    older=np.zeros(len(items),dtype=bool)
    older[np.random.default_rng(20261129).choice(len(items),256,replace=False)]=True
    rows=[]
    for split,want in [('main740',False),('repeat256',True)]:
        for k,local in enumerate(CONDITIONS):
            ids=np.flatnonzero((older[index[:,0].astype(int)]==want)&(index[:,2]==k))
            scores=defaultdict(lambda:[[],[],0])
            names=('blur','full_L15',*local)
            for r in ids:
                ann=items[int(index[r,0])][1][1]
                for p,name in enumerate(names):
                    d=det[r,p]
                    each=[d[d[:,5]==c,:5] for c in range(7)]
                    for c,s,t,n in label_detections(ann,each):
                        stat=scores[name,c]
                        stat[0].append(s);stat[1].append(t);stat[2]+=n
            for (name,c),(s,t,n) in scores.items():
                s=np.concatenate(s);t=np.concatenate(t)[np.argsort(-s)]
                rows.append(dict(model=model,split=split,scheme=k,cond=name,category=c,gt=n,
                                 ap=ap(t[t!=6]==0,n) if n else ''))
    return rows

def main():
    index=np.load(out/'regions.npz')['index']
    items=samples()
    gt=np.array([items[int(i)][1][1]['bboxes'][int(g)] for i,g,*_ in index])
    summary=[];pairs=[];amp_sensitivity=[];aps=[]
    for model in ('gift','base'):
        boxes,dets,amp=predictions(model,index)
        a,b,c=geometry(index,gt,model,boxes,dets,amp)
        summary.extend(a);pairs.extend(b);amp_sensitivity.extend(c)
        aps.extend(eval_ap(index,model,dets,items))
    save('effects',summary)
    save('contrasts',pairs)
    save('ap',aps)
    save('amplitude_sensitivity',amp_sensitivity)

if __name__=='__main__':
    main()
