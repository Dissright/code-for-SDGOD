"""Link two existing map-norm-matched interventions to held-out box relations."""
import argparse
import csv
import pickle
import sys
from pathlib import Path
import numpy as np
from relations import WORK, OUT, REF, STAGES, VIEWS, load, metrics, within, unit
from report import outcomes, fit
from visible import projections
sys.path.insert(0,str(WORK/'paired_ranking'))
from measure import iou


def predictions(rows):
    with (WORK/'size_gift/gift_clean.pkl').open('rb') as f:
        dump = pickle.load(f)
    items = sorted(zip(dump['paths'],dump['results']),key=lambda x:Path(x[0]).name)
    by_image = {i:np.flatnonzero(rows[:,1]==i) for i in np.unique(rows[:,1])}
    # Axes: intervention, perturbation, box, outcome.
    ref = np.load(WORK/'paired_ranking/gift.npy',mmap_mode='r')
    result = np.full((4,2,len(rows),6),np.nan)
    scores = np.full((2,4,2,len(rows),7),np.nan)
    ratio = np.full((2,len(rows),4),np.nan)
    for path in sorted((WORK/'gift_delta').glob('part_*.npz')):
        with np.load(path) as d:
            ids,ratios,raw = d['idx'],d['ratio'],d['raw']
        for i,r,arrays in zip(ids,ratios,raw):
            if i not in by_image:
                continue
            ann = items[i][1][1]
            take = by_image[i]
            ratio[:,take,:] = r[:,None,:]
            for v,views in enumerate(arrays):
                for m,a in enumerate([*views,ref[i,v+1]]):
                    ov = iou(a[:,:4],ann['bboxes'])
                    score = a[:,4:]
                    peak = score.max(1)
                    for k in take:
                        g,c = rows[k,2:]
                        assert ann['labels'][g]==c
                        same = np.flatnonzero(ann['labels']==c)
                        valid = (same[ov[:,same].argmax(1)]==g)&(ov[:,g]>=.5)
                        q = np.where(valid,peak,-1).argmax()
                        q_iou = np.where(valid,ov[:,g],-1).argmax()
                        if valid.any():
                            scores[:,m,v,k] = score[[q,q_iou]]
                        def margin(r):
                            return score[r,c]-np.delete(score[r],c).max() if valid.any() else 0.
                        result[m,v,k] = [score[valid,c].max(initial=0),ov[:,g].max(),
                                         valid.any() and score[q].argmax()==c,margin(q),margin(q_iou),valid.any()]
    assert np.isfinite(result).all() and np.isfinite(ratio).all()
    return result,ratio,scores


def compare(rows,boxes,values,targets,end):
    # Repeat after removing the first 48 queries used to check the pipeline.
    labels = rows[:,3]
    j = rows[:,0]
    wh = np.log(boxes[:,2:]-boxes[:,:2]+1.)
    keys = ['class_margin','neighbors','self_cos','raw_magnitude','conv_magnitude']
    names = ['score','iou','winner_margin','iou_margin','classified']
    with (OUT/f'paired_replay_{end}.csv').open('w',newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['stage','view','selection','n','metric','outcome','beta','lo','hi'])
        for stage in STAGES[1:4]:
            for v in range(2):
                def diff(s,k):
                    return values[s,k][1,v]-values[s,k][2,v]
                y = 100*np.column_stack([diff('detector',k) for k in names])
                x = np.column_stack([diff(stage,k) for k in keys])
                controls = np.column_stack([wh,wh**2,targets['score'][1,0],targets['iou'][1,0],
                                            targets['score'][1,v+1],targets['iou'][1,v+1]])
                for use,sel in [('all',j>=REF),('later',j>=432),('noncar',labels!=2)]:
                    if sel.sum()<100:
                        continue
                    cols = np.column_stack([x[sel]/x[sel].std(0),controls[sel],np.eye(7)[labels[sel]][:,np.unique(labels[sel])]])
                    for k,name in enumerate(keys):
                        design = np.roll(cols,-k,axis=1)
                        beta,se = fit(design,y[sel],j[sel])
                        for target,b,h in zip(names,beta,1.96*se):
                            writer.writerow([stage,VIEWS[v+1],use,sel.sum(),name,target,b,b-h,b+h])


def run(end):
    rows,boxes,z = load(end)
    n = np.count_nonzero(rows[:,0]<REF)
    with np.load(OUT/f'metrics_{end}.npz') as x:
        np.testing.assert_array_equal(x['rows'],rows[n:])
        np.testing.assert_array_equal(x['gallery'],rows[:n])
        ids = x['idx']
    rows = rows[n:]
    actual,ratio,scores = predictions(rows)
    similarities = []
    targets = outcomes(rows)
    values = {}
    for k,(name,v) in enumerate(targets.items()):
        np.testing.assert_allclose(v[1,1:],actual[3,:,:,k])
    for k,name in enumerate([*targets,'winner_margin','iou_margin','valid']):
        values['detector',name] = actual[[3,0,2,1],:,:,k]
    weights = projections()
    peers = within(rows)
    for s in (1,2,3):
        base,gift = z[:3,:,s,0].transpose(1,0,2,3).astype('float32')
        # Each global map coefficient also applies before spatial resampling.
        # These are pre-resampling descriptors, never fed to the detector.
        clean_delta = gift[0]-base[0]
        aligned = base[1:]+clean_delta
        generic = gift[1:].copy()
        generic[:,n:] += (base[:1,n:]-base[1:,n:])*ratio[:,:,s,None]
        inputs = np.concatenate([gift,aligned,generic])
        m = metrics(inputs,n,rows[:,3],ids,peers)
        sim = unit(inputs[:,n:])@unit(gift[0,:n]).T
        similarities.append(sim[:,np.arange(len(rows))[:,None,None],ids].mean(-1))
        change = inputs[1:,n:].reshape(3,2,len(rows),-1) - gift[None,1:,n:]
        for name,signal in [('raw',change),('conv',change@weights[s][1])]:
            mag = np.linalg.norm(signal,axis=-1)
            values[STAGES[s],name+'_magnitude'] = mag/mag[1].mean(1,keepdims=True)
        for k in ('self_cos','neighbors','id_top1','class_margin','auc','correct'):
            a = m[k][1:].reshape(3,2,-1).astype(float)
            with np.load(OUT/f'metrics_{end}.npz') as data:
                np.testing.assert_allclose(a[0],data['inner_'+STAGES[s]+'_'+k][1,1:3],atol=2e-5)
            values[STAGES[s],k] = a
    compare(rows,boxes[n:],values,targets,end)
    np.savez(OUT/f'choice_{end}.npz',rows=rows,**{s+'_'+k:a for (s,k),a in values.items()})
    np.savez(OUT/f'rivals_{end}.npz',rows=rows,scores=scores,similarities=similarities)
    count = end-REF
    w = np.random.default_rng(632).multinomial(count,np.full(count,1/count),size=1000)
    w = np.vstack([np.ones(count),w])[:,rows[:,0]-REF]
    w /= w.sum(1,keepdims=True)
    with (OUT/f'replay_{end}.csv').open('w',newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['stage','metric','view','gift','aligned','generic','shift','contrast','diff','lo','hi'])
        for (stage,name),scores in values.items():
            for v in range(2):
                a = 100*(w@scores[:,v].T)
                points = list(a[0])+['']*(4-a.shape[1])
                for i,j,contrast in [(1,0,'aligned-gift'),(2,0,'generic-gift'),(1,2,'aligned-generic')]:
                    d = a[:,i]-a[:,j]
                    writer.writerow([stage,name,VIEWS[v+1],*points,contrast,d[0],*np.percentile(d[1:],[2.5,97.5])])
                if v==1 and stage in ('detector','b23'):
                    print(stage,name,np.round(a[0],3),'aligned-generic',np.round(np.percentile(d[1:],[2.5,97.5]),3))


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--end',type=int,default=996)
    run(p.parse_args().end)
