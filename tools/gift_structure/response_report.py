"""Compare matched-rank residual responses on the same input; source-only diagnostics."""
import csv
import sys
from pathlib import Path
import numpy as np

from structure import OUT, ORDER
from spaces import SPACES
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'gift_relations'))
from relations import gallery, REF, VIEWS, unit

DEST = OUT/'response'
NAMES = ('project',)+SPACES
CLASSES = ('bus','bike','car','motor','person','rider','truck')
GROUPS = {'all':slice(None),'qkv':slice(0,None,2),'proj':slice(1,None,2)}


def load(end):
    grids, pools, tokens, rows, boxes, errors = [],[],[],[],[],[]
    for j in range(end):
        with np.load(DEST/f'img_{j:04d}.npz') as z:
            assert z['idx']==ORDER[j]
            np.testing.assert_array_equal(z['names'],NAMES)
            np.testing.assert_array_equal(z['views'],VIEWS)
            grids.append(z['grid'])
            errors.append(float(z['err']))
            if len(z['gt']):
                rows.extend((j,ORDER[j],g,c) for g,c in zip(z['gt'],z['labels']))
                boxes.append(z['boxes'])
                pools.append(z['pool'])
                tokens.append(z['token'])
    assert max(errors)<1e-5
    print('views checked',4*len(pools),'max relative error',max(errors))
    # grid [image,view,module,space], pool [box,view,module,region,space,6]
    return (np.stack(grids).astype(float),np.concatenate(pools,3).transpose(3,0,1,2,4,5),
            np.concatenate(tokens,3).transpose(3,0,1,2,4),np.array(rows),np.concatenate(boxes))


def resamples(n):
    w=np.ones((1001,n))
    w[1:]=np.random.default_rng(19381).multinomial(n,[1/n]*n,1000)
    return w


def paired(w,rows):
    n=w.shape[1]
    def calc(a):
        # a [box,view,space]. Give each category equal influence; cluster by image.
        sums=np.zeros((7,n,4,4))
        cnt=np.zeros((7,n))
        j,_,_,c=rows.T
        np.add.at(sums,(c,j-REF),a)
        np.add.at(cnt,(c,j-REF),1.)
        counts=w@cnt.T
        y=(w@sums.transpose(1,0,2,3).reshape(n,-1)).reshape(len(w),7,4,4)
        y=y/np.where(counts>0,counts,np.nan)[:,:,None,None]
        return y.mean(1),y[0]
    return calc


def dump(writer,group,key,y,classes=None):
    # Random control = mean of two metrics, never an averaged feature vector.
    def add_random(x):
        return np.concatenate((x,x[...,2:4].mean(-1,keepdims=True)),axis=-1)
    y=add_random(y)
    if classes is not None:
        classes=add_random(classes)
    spaces=(*NAMES,'random_mean')
    for v,name in enumerate((*VIEWS,'low-clean','defocus-clean','cast-clean')):
        def sel(x):
            return x[:,v] if v<4 else x[:,v-3]-x[:,0]
        scores=sel(y)
        by_class=sel(classes) if classes is not None else np.full((7,5),np.nan)
        for i,b in [(i,None) for i in range(5)]+[(0,1),(0,4)]:
            value=scores[:,i] if b is None else scores[:,i]-scores[:,b]
            sub=by_class[:,i] if b is None else by_class[:,i]-by_class[:,b]
            vals=value[1:][np.isfinite(value[1:])]
            ci=np.percentile(vals,[2.5,97.5])
            label=spaces[i] if b is None else spaces[i]+'-'+spaces[b]
            writer.writerow([group,key,name,label,value[0],*ci,len(vals),*sub])


def readout(pool,token,n,ids,labels):
    # group-specific scale from reference clean images only. Equalize clean layer RMS.
    a,b=pool[:,:,:,0],pool[:,:,:,1]
    local=a-b
    size=np.sqrt(np.mean(np.sum(local[:n,0]**2,axis=-1),axis=0))
    assert (size>0).all()
    x=local/size[None,None,:,:,None]
    # Shape [object,view,space,module*6].
    x=x.transpose(0,1,3,2,4).reshape(len(x),4,4,-1)
    q=unit(x[n:])
    cos=(q*q[:,:1]).sum(-1)
    centered=unit(x[n:]-x[:n,0].mean(0))
    metrics={'raw_cos':cos,'center_cos':(centered*centered[:,:1]).sum(-1)}
    # Energy averaged inside each mask BEFORE pooling vectors.
    e=token[n:]
    metrics['fg_win_pct']=100*(e[:,:,:,0]>e[:,:,:,1]).mean(2)
    metrics['fg_contrast_pct']=100*((e[:,:,:,0]-e[:,:,:,1])/(e[:,:,:,0]+e[:,:,:,1])).mean(2)
    # Cross-class foreground direction: exclude evaluated category in reference images.
    wins=np.empty_like(cos)
    accuracy=np.empty_like(cos)
    for k in range(7):
        train=pool[:n,0][labels[:n]!=k]
        test=pool[n:][labels[n:]==k]
        axis=unit((train[:,:,0]-train[:,:,1]).mean(0))
        center=train.mean((0,2))
        score=((test-center[None,None,:,None,:,:])*axis[None,None,:,None,:,:]).sum(-1)
        wins[labels[n:]==k]=100*(score[:,:,:,0]>score[:,:,:,1]).mean(2)
        accuracy[labels[n:]==k]=50*((score[:,:,:,0]>0).mean(2)+(score[:,:,:,1]<=0).mean(2))
    metrics.update(fg_direction_pct=wins,fg_balanced_pct=accuracy)
    # Compare each query to the same 5 size-matched clean objects per class, in distinct images.
    # Subtract the clean reference mean to avoid mistaking the common response for class information.
    query=labels[n:]
    for key,z in [('local',x),('center',x-x[:n,0].mean(0))]:
        winner=np.empty_like(cos)
        gap=np.empty_like(cos)
        for m in range(4):
            u=unit(z[:,:,m])
            gallery_mean=u[:n,0][ids].mean(2)
            sim=np.einsum('ivd,icd->ivc',u[n:],gallery_mean,optimize=True)
            winner[:,:,m]=100*(sim.argmax(2)==query[:,None])
            own=sim[np.arange(len(query)),:,query].copy()
            sim[np.arange(len(query)),:,query]=-np.inf
            gap[:,:,m]=own-sim.max(2)
        metrics[key+'_class_pct']=winner
        metrics[key+'_class_margin']=gap
    return metrics


def run(end,ref=REF):
    grid,pool,token,rows,boxes=load(end)
    n,ids=gallery(rows,boxes,ref)
    assert np.array_equal(rows[:n,0]<ref,np.ones(n,dtype=bool))
    if end==996:
        assert (n,len(rows))==(1700,4532)
    w=resamples(end-ref)
    calc=paired(w,rows[n:])
    dest=DEST/('summary.csv' if end==996 else 'preview.csv')
    with dest.with_suffix('.tmp').open('w',newline='') as f:
        writer=csv.writer(f)
        writer.writerow(['group','metric','view','comparison','value','lo','hi','valid',*CLASSES])
        for group,sl in GROUPS.items():
            a=grid[ref:,:,sl,:]
            rms=np.sqrt((w@a.sum(2).reshape(len(a),-1)).reshape(len(w),4,4)/len(a))
            dump(writer,group,'grid_rms',rms)
            relative=rms/rms[:,:,:1]
            dump(writer,group,'rms_relative',relative)
            for key,b in readout(pool[:,:,sl].astype(float),token[:,:,sl].astype(float),n,ids,rows[:,3]).items():
                assert b.shape==(len(rows)-n,4,4) and np.isfinite(b).all(),key
                dump(writer,group,key,*calc(b))
            print('done',group,flush=True)
    dest.with_suffix('.tmp').replace(dest)
    if end==996:
        with (DEST/'modules.csv').open('w',newline='') as f:
            writer=csv.writer(f)
            writer.writerow(['block','layer','view','space','clean_ref_rms','test_rms','fg_rms','bg_rms','alpha_multiplier'])
            ref_rms=np.sqrt(grid[:ref,0].mean(0))
            test_rms=np.sqrt(grid[ref:].mean(0))
            region=np.sqrt(token[n:].mean(0,dtype=float))
            for i in range(32):
                for v,view in enumerate(VIEWS):
                    for m,space in enumerate(NAMES):
                        writer.writerow([8+i//2,('qkv','proj')[i%2],view,space,ref_rms[i,m],test_rms[v,i,m],
                                         *region[v,i,:,m],ref_rms[i,0]/ref_rms[i,m]])


if __name__=='__main__':
    run(int(sys.argv[1]) if len(sys.argv)>1 else len(ORDER))
