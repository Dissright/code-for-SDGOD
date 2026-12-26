"""Re-score previous multi-scale donor swaps on the identical source images and resamples."""
import argparse
import pickle
from pathlib import Path
import numpy as np
from patch_replay_report import evaluate, read, row, write_csv
from patch_spec import DEST,VERSION,MODES,FIRST
from structure import WORK,ORDER,VIEWS
from detection import iou


PREVIOUS=('delta','delta_shift','frozen')


def old_predictions(ids):
    n=len(ORDER)
    prior=np.sort(np.random.default_rng(20261129).choice(n,256,replace=False))
    order=np.r_[prior,np.setdiff1d(np.arange(n),prior)]
    old=np.empty((n,2,3,900,11),'float32')
    for k in range(0,n,16):
        with np.load(WORK/f'gift_delta/part_{k:04d}.npz') as z:
            np.testing.assert_array_equal(z['idx'],order[k:k+16])
            err=z['errors']
            assert err.shape==(3,11) and err[:,:4].max()<.002 and err[:,4:].max()<1e-5
            old[z['idx']]=z['raw']
    assert np.isfinite(old).all()
    return old[ids]


def cohort(ids):
    src=WORK/'gift_transfer'
    img,g,c=np.load(src/'gift.npz')['rec'][0,:,:3].astype(int).T
    off,full=[np.load(src/f'{name}_cls.npy') for name in ('off','gift')]
    valid=np.isfinite(off+full).all((1,2))
    select=valid&(off[:,0,0]!=c)&(full[:,0,0]==c)
    assert select.sum()==92
    sel=select&np.isin(img,ids)
    return list(zip(np.searchsorted(ids,img[sel]),g[sel],c[sel]))


def successes(data,anns,cases):
    result=[]
    for j,g,c in cases:
        x=data[j]
        assert anns[j]['labels'][g]==c
        ov=iou(x[:,:4],anns[j]['bboxes'])
        same=np.flatnonzero(anns[j]['labels']==c)
        ok=(same[ov[:,same].argmax(1)]==g)&(ov[:,g]>=.5)
        result.append(ok.any() and x[ok,4:].argmax()%7==c)
    return np.asarray(result)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--previous-only',action='store_true')
    args=parser.parse_args()
    ids=np.sort(ORDER[FIRST:])
    ref=np.load(WORK/'paired_ranking/gift.npy',mmap_mode='r')[ids]
    old=old_predictions(ids)
    with (WORK/'size_gift/gift_clean.pkl').open('rb') as fp:
        dump=pickle.load(fp)
    items=sorted(zip(dump['paths'],dump['results']),key=lambda t:Path(t[0]).name)
    anns=[items[i][1][1] for i in ids]
    n=len(ids)
    w=np.ones((1001,n),'int32')
    w[1:]=np.random.default_rng(891).multinomial(n,[1/n]*n,1000)
    cases=cohort(ids)
    path=DEST/'previous.npz'
    if args.previous_only or not path.exists():
        scores={}
        for v,view in enumerate(VIEWS[1:]):
            for k,name in enumerate(('native',*PREVIOUS)):
                x=ref[:,v+1] if not k else old[:,v,k-1]
                a=evaluate(x,ids,items,anns,w)
                scores[view+'_'+name]=a
                print(view,name,a[0,:,0].mean(),successes(x,anns,cases).sum(),len(cases),flush=True)
        tmp=path.with_suffix('.tmp.npz')
        np.savez(tmp,ids=ids,version=VERSION,**scores)
        tmp.replace(path)
    if args.previous_only:
        return
    actual,raw,_=read(len(ORDER))
    np.testing.assert_array_equal(actual,ids)
    rows=[['view','term','metric','value','lo','hi','loo_min','loo_max',*dump['classes']]]
    records=[['view','mode','n','correct','rescued','lost']]
    with np.load(DEST/'stats.npz') as new,np.load(path) as prev:
        for f in (new,prev):
            np.testing.assert_array_equal(f['ids'],ids)
            assert f['version']==VERSION
        for v,view in enumerate(VIEWS[1:]):
            values={k:prev[view+'_'+k] for k in ('native',*PREVIOUS)}
            np.testing.assert_array_equal(new['normal_'+view+'_native'],values['native'])
            values['both']=new['normal_'+view+'_both']
            for a,b in [('delta','native'),('delta_shift','native'),('frozen','native'),('delta','both'),('frozen','both'),('frozen','delta')]:
                values[a+'-'+b]=values[a]-values[b]
            for term,data in values.items():
                for m,key in enumerate(('ap50','integral')):
                    rows.append([view,term,key,*row(data[m])])
            pred={'native':ref[:,v+1],**{k:old[:,v,j] for j,k in enumerate(PREVIOUS)},
                  **{k:raw[:,v,j,:,:11] for j,k in enumerate(MODES)}}
            base=successes(pred['native'],anns,cases)
            for name,x in pred.items():
                hit=successes(x,anns,cases)
                records.append([view,name,len(hit),hit.sum(),(hit&~base).sum(),(~hit&base).sum()])
    write_csv(DEST/'bridge.csv',rows)
    write_csv(DEST/'cohort.csv',records)


if __name__=='__main__':
    main()
