"""Paired readout of native detections and fixed-path scores, in AP points."""
import argparse
import csv
import pickle
from pathlib import Path
import numpy as np
from patch_spec import DEST,FIRST,STEP,MODES,VERSION,validate
from structure import WORK,ORDER,VIEWS
from detection import top300,bootstrap
from integral import measure,check


def read(end):
    ids=ORDER[FIRST:end]
    order=np.argsort(ids)
    raw=np.empty((len(ids),2,len(MODES),900,18),'float32')
    stats=[]
    checks=[]
    errors=[]
    for j in range(FIRST,end,STEP):
        with np.load(DEST/f'part_{j:04d}.npz') as z:
            validate(z,ORDER[j:j+STEP])
            raw[j-FIRST:j-FIRST+STEP]=z['raw']
            stats.append(z['stats'])
            checks.append(z['checks'])
            errors.append(z['errors'])
    stats=np.concatenate(stats)[order].astype(float)
    assert np.isfinite(raw).all() and np.isfinite(stats).all()
    assert stats.shape==(len(ids),2,32,9) and stats[...,4].max()<1e-4 and not stats[...,7:].any()
    assert (stats[...,3]<=stats[...,2]+1e-6).all()
    errors=np.concatenate(errors).reshape(-1,2)
    checks=np.concatenate(checks)
    print('native',len(errors),errors.max(0),'self',len(checks),checks.max(0),
          'scale norm error',stats[...,4].max(),flush=True)
    return ids[order],raw[order],stats


def contrasts(values):
    x=values['native']
    out=dict(values)
    out.update({k+'-native':values[k]-x for k in MODES})
    d=values['direction']
    l=values['length']
    a=values['both']
    out['phi_length']=(l-x+a-d)/2
    out['phi_direction']=(d-x+a-l)/2
    out['interaction']=a-l-d+x
    out['direction-length']=d-l
    for k in ('shift','scale'):
        out['both-'+k]=a-values[k]
    np.testing.assert_allclose(out['phi_direction']+out['phi_length'],a-x,atol=1e-9)
    return out


def row(data):
    avg=data.mean(0)
    ci=np.percentile(avg[1:],[2.5,97.5])
    loo=(data[:,0].sum()-data[:,0])/6
    return [avg[0],*ci,loo.min(),loo.max(),*data[:,0]]


def evaluate(raw,ids,items,anns,w):
    outputs={i:top300(x) for i,x in zip(ids,raw)}
    return np.stack([bootstrap(outputs,items,ids,w),measure(raw,anns,w)])


def write_csv(path,rows):
    tmp=path.with_suffix('.tmp')
    with tmp.open('w',newline='') as fp:
        csv.writer(fp).writerows(rows)
    tmp.replace(path)


def energy(stats,w,path):
    rows=[['view','group','metric','value','lo','hi']]
    for v,view in enumerate(VIEWS[1:]):
        for group,sl in [('all',slice(None)),('qkv',slice(0,None,2)),('proj',slice(1,None,2))]:
            s=w@stats[:,v,sl].mean(1)/len(stats)
            for key,x in [('cosine',s[:,5]),('length_fraction_pct',100*s[:,3]/s[:,2]),
                          ('rms_drift_over_clean',np.sqrt(s[:,2]/s[:,0])),
                          ('rms_native_scale_drift_over_rotation',np.sqrt(s[:,6]/s[:,2]))]:
                rows.append([view,group,key,x[0],*np.percentile(x[1:],[2.5,97.5])])
    write_csv(path,rows)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--end',type=int,default=len(ORDER))
    end=parser.parse_args().end
    assert FIRST<end<=len(ORDER) and (end==len(ORDER) or end%STEP==0)
    suffix='' if end==len(ORDER) else f'_partial_{end-FIRST}'
    check()
    ids,raw,stats=read(end)
    with (WORK/'size_gift/gift_clean.pkl').open('rb') as fp:
        dump=pickle.load(fp)
    items=sorted(zip(dump['paths'],dump['results']),key=lambda t:Path(t[0]).name)
    anns=[items[i][1][1] for i in ids]
    gt=np.stack([np.bincount(a['labels'],minlength=7) for a in anns])
    n=len(ids)
    w=np.ones((1001,n),'int32')
    w[1:]=np.random.default_rng(891).multinomial(n,[1/n]*n,1000)
    w=w[(w@gt>0).all(1)]
    assert len(w)>1
    if not suffix:
        assert gt.sum()==4101 and len(w)==1001
    print('images, ground truth, valid resamples',n,gt.sum(0),len(w)-1,flush=True)
    energy(stats,w,DEST/f'energy{suffix}.csv')
    ref=np.load(WORK/'paired_ranking/gift.npy',mmap_mode='r')[ids]
    rows=[['path','view','term','metric','value','lo','hi','loo_min','loo_max',*dump['classes']]]
    arrays={}
    for v,view in enumerate(VIEWS[1:]):
        base=ref[:,v+1]
        native=evaluate(base,ids,items,anns,w)
        for path in ('normal','fixed'):
            values={'native':native}
            for j,key in enumerate(MODES):
                preds=raw[:,v,j]
                x=preds[:,:,:11] if path=='normal' else np.concatenate([base[:,:,:4],preds[:,:,11:]],axis=2)
                values[key]=evaluate(x,ids,items,anns,w)
            arrays[path,view]=contrasts(values)
            print(path,view,'AP', {k:round(a[0,:,0].mean(),3) for k,a in values.items()},flush=True)
    for view in VIEWS[1:]:
        # Fixed uses native spatial references. The remainder includes all interactions.
        arrays['normal_minus_fixed',view]={k:x-arrays['fixed',view][k] for k,x in arrays['normal',view].items()}
    for path in ('normal','fixed','normal_minus_fixed'):
        arrays[path,'defocus-low']={k:x-arrays[path,VIEWS[1]][k] for k,x in arrays[path,VIEWS[2]].items()}
    for (path,view),values in arrays.items():
        for name,scores in values.items():
            for m,metric in enumerate(('ap50','integral')):
                rows.append([path,view,name,metric,*row(scores[m])])
    write_csv(DEST/f'summary{suffix}.csv',rows)
    if not suffix:
        tmp=DEST/'stats.tmp.npz'
        np.savez(tmp,ids=ids,version=VERSION,**{f'{p}_{v}_{k}':a for (p,v),d in arrays.items()
                  if p!='normal_minus_fixed' and v in VIEWS for k,a in d.items() if k in (*MODES,'native')})
        tmp.replace(DEST/'stats.npz')
    print('wrote',len(rows)-1,'rows',suffix,flush=True)


if __name__=='__main__':
    main()
