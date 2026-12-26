from pathlib import Path
import numpy as np,sys,csv,pickle
out=Path(__file__).resolve().parent
with (out.parent/'size_gift/gift_clean.pkl').open('rb') as f: dump=pickle.load(f)
items=sorted(zip(dump['paths'],dump['results']),key=lambda row:Path(row[0]).name)
import importlib.util
spec=importlib.util.spec_from_file_location('rank_measure',out.parent/'paired_ranking/measure.py');ops=importlib.util.module_from_spec(spec);spec.loader.exec_module(ops)
W=np.ones((1001,996),dtype='int32');W[1:]=np.random.default_rng(891).multinomial(996,np.full(996,1/996),size=1000)
first=np.sort(np.random.default_rng(20261129).choice(996,256,replace=False));order=np.r_[first,np.setdiff1d(np.arange(996),first)]
for name in sys.argv[1:]:
    if name in ['gift','base']:raw=np.load(out.parent/f'paired_ranking/{name}.npy',mmap_mode='r')
    else:raw=np.concatenate([np.load(p)['raw'][:,['off','rot','diag'].index(name)] for p in sorted(out.glob('part_*.npz'))])[np.argsort(order)]
    rows=[]
    for i,(_,(_,ann,_)) in enumerate(items):
        gt=ann['bboxes']; labs=ann['labels']
        arr=np.empty((len(gt),3,4));arr.fill(np.nan)
        for t,x in enumerate(raw[i]):
            ov=ops.iou(x[:,:4],gt);sc=x[:,4:];best=sc.max(1)
            for g,c in enumerate(labs):
                same=np.flatnonzero(labs==c);ok=(same[ov[:,same].argmax(1)]==g)&(ov[:,g]>=.5)
                if not ok.any():continue
                q=np.argmax(np.where(ok,ov[:,g],-1));p=np.argmax(np.where(ok,best,-1))
                a=sc[p].copy();a[c]=-1
                arr[g,t]=sc[p].argmax(),sc[q].argmax(),sc[p,c]-a.max(),ov[q,g]
        rows.extend(arr)
    np.save(out/f'{name}_cls.npy',np.array(rows))
labels=np.load(out/'gift.npz')['rec'][0];ids,_,labs=labels[:,:3].astype(int).T
with (out/'sensitivity.csv').open('w') as f:
    wr=csv.writer(f);wr.writerow(['contrast','method','clean','low','defocus','defocus_minus_clean','lo','hi','support','change256','change740','micro_change'])
    for ctrl in ['base','off','rot','diag']:
        if not (out/f'{ctrl}_cls.npy').exists():continue
        left=np.load(out/'gift_cls.npy');right=np.load(out/f'{ctrl}_cls.npy');keep=np.isfinite(left+right).all((1,2))
        for method,k in [('score',0),('iou',1),('margin',2),('stable_score',0),('high_iou',1)]:
            q=keep.copy()
            if method=='stable_score':
                aa=np.stack([np.load(out/f'{s}.npz')['rec'][:,:,7] for s in ('gift',ctrl)])
                q&=np.ptp(aa,axis=(0,1))<=.05
            if method=='high_iou':q&=np.minimum(left[:,:,3],right[:,:,3]).min(1)>=.7
            d=(left[:,:,k]-right[:,:,k]) if k==2 else ((left[:,:,k]==labs[:,None]).astype(float)-(right[:,:,k]==labs[:,None]))
            means=[];diff=[];subsets=[]
            for c in range(7):
                mask=q&(labs==c);i=ids[mask];v=d[mask];means.append(v.mean(0) if len(v) else np.full(3,np.nan));z=v[:,2]-v[:,0]
                num=W@np.bincount(i,weights=z,minlength=996);den=W@np.bincount(i,minlength=996)
                diff.append(np.divide(num,den,where=den>0,out=np.full(len(W),np.nan)))
                isin=np.isin(i,first);subsets.append([z[isin].mean() if isin.any() else np.nan,z[~isin].mean() if (~isin).any() else np.nan])
            z=np.mean(diff,axis=0)*100;wr.writerow(['gift-'+ctrl,method,*(np.mean(means,0)*100),z[0],*(np.nanpercentile(z[1:],[2.5,97.5]) if np.isfinite(z[1:]).any() else [np.nan,np.nan]),q.sum(),*(np.mean(subsets,0)*100),100*(d[q,2]-d[q,0]).mean()])
