"""Paired inference on common eligible objects. All class means are equally weighted."""
from pathlib import Path
import csv,sys,numpy as np
out=Path(__file__).resolve().parent
models={m:dict(np.load(out/f'{m}.npz')) for m in sys.argv[1:]}
views=['clean','low_contrast','defocus','low_minus_clean','defocus_minus_clean','perturbed_mean_minus_clean']
classes='bus bike car motor person rider truck'.split()
n=996
weights=np.ones((1001,n),dtype='int32');weights[1:]=np.random.default_rng(891).multinomial(n,np.full(n,1/n),size=1000)
first=np.sort(np.random.default_rng(20261129).choice(n,256,replace=False))
W=weights.astype(float)
ids,_,labels=models['gift']['rec'][0,:,:3].astype(int).T
for m,d in models.items():assert np.all(d['rec'][:,:,:3]==models['gift']['rec'][:,:,:3])
def estimate(mask,values,neg=None):
    res=[]
    for c in range(7):
        sel=mask & (labels==c);i=ids[sel];x=values[sel]
        if neg is None:
            y=W @ np.bincount(i,weights=x,minlength=n);z=W @ np.bincount(i,minlength=n)
        else:
            # negative is the strongest background from the same class in each other image.
            # Resample positive and negative images jointly, excluding all self pairs.
            v=neg[:,c];order=np.argsort(v);k=np.searchsorted(v[order],x,side='right')
            below=np.cumsum(W[:,order],axis=1)
            above=np.concatenate([W.sum(1)[:,None],W.sum(1)[:,None]-below],axis=1)
            y=np.zeros(len(W));z=np.zeros(len(W))
            for start in range(0,len(i),200):
                sl=slice(start,start+200);a=i[sl];w=W[:,a]
                y+=(w*(above[:,k[sl]]-w*(v[a]>x[sl]))).sum(1)
                z+=(w*(n-w)).sum(1)
        res.append(np.divide(y,z,where=z>0,out=np.full(len(W),np.nan)))
    return np.stack(res)*100

def record(name,metric,y):
    # y has axes [view,class,replicate]
    a,b,c=y; full=np.array([a,b,c,b-a,c-a,(b+c)/2-a]); orig=full[:,:,0];avg=full.mean(1)
    for k,(label,stat) in enumerate(zip(views,avg)):
        loo=(orig[k].sum()-orig[k])/6
        valid=stat[1:][np.isfinite(stat[1:])]
        row=[name,metric,label,stat[0],*np.percentile(valid,[2.5,97.5]),len(valid),loo.min(),loo.max(),*orig[k]]
        wr.writerow(row)

def comparison(tag,names):
    global wr
    eligible=np.logical_and.reduce([models[m]['rec'][:,:,4].all(0) for m in names])
    print(tag,'eligible',eligible.sum(),len(eligible),np.bincount(labels[eligible]))
    result={}
    for m in names:
        d=models[m];q=d['rec'];vals={'AP50':d['ap']}
        for metric,key,mask in [('best_iou_x100',3,np.ones(len(ids),bool)),('coverage',4,np.ones(len(ids),bool)),('class_top1',5,eligible),('bg_outranks',6,eligible),('chosen_iou_x100',7,eligible)]:
            vals[metric]=np.array([estimate(mask,q[t,:,key],d['neg'][t] if key==6 else None) for t in range(3)])
        result[m]=vals
    coefs={m:{m:1} for m in names}
    if 'base' in names:coefs.update({'gift-base':{'gift':1,'base':-1}})
    else:
        coefs.update({'gift-off':{'gift':1,'off':-1},'gift-rot':{'gift':1,'rot':-1},'gift-diag':{'gift':1,'diag':-1},'interaction':{'gift':1,'off':1,'diag':-1,'rot':-1},'rot-off':{'rot':1,'off':-1},'diag-off':{'diag':1,'off':-1}})
    with (out/f'{tag}.csv').open('w') as f:
        wr=csv.writer(f);wr.writerow(['test','metric','view','point','lo','hi','valid','loo_min','loo_max',*classes])
        for name,co in coefs.items():
            for met in result['gift']:
                record(name,met,sum(v*result[m][met] for m,v in co.items()))
    with (out/f'{tag}_check.csv').open('w') as f:
        w=csv.writer(f);w.writerow(['test','variant','clean','low','defocus'])
        for name,co in coefs.items():
            for k in ['256','740','integral']:
                w.writerow([name,k,*sum(v*(models[m]['integral'] if k=='integral' else models[m]['sub'][:,int(k=='740')]).mean(1) for m,v in co.items())])
if 'base' in models:comparison('detectors',['base','gift'])
if 'off' in models:comparison('branches',['off','rot','diag','gift'])
