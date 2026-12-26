"""Fixed disturbed boxes, same best-localized query, with matched source-only targets."""
import argparse
import pickle
from pathlib import Path
import numpy as np
from patch_spec import DEST,MODES,FIRST
from patch_replay_report import read,row,write_csv,contrasts
from structure import WORK,VIEWS,ORDER
from errors import overlap


def best(boxes,ann):
    labels=np.concatenate([ann['labels'],ann['labels_ignore']])
    ov=overlap(boxes,np.concatenate([ann['bboxes'],ann['bboxes_ignore']]))
    q=np.full(len(ann['labels']),-1)
    for c in np.unique(ann['labels']):
        same=np.flatnonzero(labels==c)
        owner=same[ov[:,same].argmax(1)]
        for g in same[same<len(q)]:
            k=np.where(owner==g,ov[:,g],-1).argmax()
            if owner[k]==g and ov[k,g]>=.5:
                q[g]=k
    return q


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--end',type=int,default=len(ORDER))
    end=p.parse_args().end
    ids,raw,_=read(end)
    ref=np.load(WORK/'paired_ranking/gift.npy',mmap_mode='r')[ids]
    with (WORK/'size_gift/gift_clean.pkl').open('rb') as f:
        d=pickle.load(f)
    items=sorted(zip(d['paths'],d['results']),key=lambda t:Path(t[0]).name)
    sums=np.zeros((len(ids),7,2,2+len(MODES),3))
    num=np.zeros((len(ids),7))
    for j,i in enumerate(ids):
        ann=items[i][1][1]
        matched=np.stack([best(x[:,:4],ann) for x in ref[j]])
        for g in np.flatnonzero((matched>=0).all(0)):
            c=ann['labels'][g]
            num[j,c]+=1
            clean=ref[j,0,matched[0,g],4:]
            for v in range(2):
                k=matched[v+1,g]
                x=np.vstack([clean,ref[j,v+1,k,4:],raw[j,v,:,k,11:]])
                gap=x[:,c]-np.delete(x,c,axis=1).max(1)
                sums[j,c,v]+=np.column_stack([x[:,c],gap,x.argmax(1)==c])
    n=len(ids)
    w=np.ones((1001,n),'int32')
    w[1:]=np.random.default_rng(891).multinomial(n,[1/n]*n,1000)
    w=w[(w@num>0).all(1)]
    if end==len(ORDER):
        assert len(w)==1001
    vals=(w@sums.reshape(n,-1)).reshape(len(w),*sums.shape[1:])
    vals=100*vals/(w@num)[:,:,None,None,None]
    vals=vals.transpose(2,3,4,1,0)
    rows=[['view','term','metric','value','lo','hi','loo_min','loo_max',*d['classes']]]
    print('matched',num.sum(),num.sum(0),flush=True)
    for v,view in enumerate(VIEWS[1:]):
        x=dict(zip(('clean','native',*MODES),vals[v]))
        x['clean-native']=x['clean']-x['native']
        for name,table in contrasts(x).items():
            for metric,z in zip(('true_score','margin','correct'),table):
                rows.append([view,name,metric,*row(z)])
    suffix='' if end==len(ORDER) else f'_partial_{end-FIRST}'
    write_csv(DEST/f'targets{suffix}.csv',rows)


if __name__=='__main__':
    main()
