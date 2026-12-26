"""Intervals conditional on a disjoint gallery and paired detection regressions."""
import argparse
import csv
import numpy as np
from relations import OUT, WORK, REF, STAGES, VIEWS


def reduce_metrics(x, end):
    rows = x['rows']
    j,_,_,y = rows.T
    keys = [k for k in x.files if k.split('_')[0] in ('inner','centered','local')]
    data = np.stack([x[k] for k in keys],axis=-1)*100
    n = end-REF
    boot = np.random.default_rng(632).multinomial(n,np.full(n,1/n),size=1000)
    # The same draw for all modes, views, metrics and all boxes of an image.
    weights = np.vstack([np.ones(n),boot])[:,j-REF]
    with (OUT/f'paired_{end}.csv').open('w',newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['variant','stage','metric','view','group','n','off','gift','diff','lo','hi','interaction','ilo','ihi'])
        for scene in (False,True):
            sel = np.array(['_scene_' in k for k in keys])==scene
            subkeys = np.array(keys)[sel]
            a = data[:,:,:,sel]
            ok = np.isfinite(a[0,0,:,0])
            assert np.isfinite(a[:,:,ok]).all() and np.isnan(a[:,:,~ok]).all()
            group = {'micro':ok,'car':ok&(y==2),'other':ok&(y!=2)}
            if not scene:
                group['macro'] = ok
            for g,idx in group.items():
                w = weights[:,idx]
                if g=='macro':
                    denom = w @ np.eye(7)[y[idx]]
                    if (denom[0]==0).any():
                        continue
                    w = w/np.where(denom[:,y[idx]]>0,7*denom[:,y[idx]],np.nan)
                else:
                    w = w/np.where(w.sum(1,keepdims=True)>0,w.sum(1,keepdims=True),np.nan)
                # Resample differences only. Single scores are point estimates.
                both = np.einsum('mvnd,n->mvd',a[:,:,idx],w[0])
                delta = a[1,:,idx,:]-a[0,:,idx,:]
                assert delta.shape == (idx.sum(),4,len(subkeys))
                paired = (w@delta.reshape(idx.sum(),-1)).reshape(len(w),4,-1)
                np.testing.assert_allclose(paired[0],both[1]-both[0],atol=1e-8)
                rel = paired-paired[:,:1]
                for v,view in enumerate(VIEWS):
                    for k,key in enumerate(subkeys):
                        if v==0 and not key.endswith(('auc','correct','class_margin','scene_margin','id_margin')):
                            continue
                        line = [*key.split('_',2),view,g,idx.sum(),*both[:,v,k]]
                        for vals in (paired[:,v,k],rel[:,v,k]):
                            line.extend([vals[0],*np.nanpercentile(vals[1:],[2.5,97.5])])
                        writer.writerow(line)


def outcomes(rows):
    raw = []
    for name in ('off','gift'):
        rec = np.load(WORK/f'gift_transfer/{name}.npz')['rec']
        ids = {(int(i),int(g)):k for k,(i,g) in enumerate(rec[0,:,:2])}
        selected = rec[:,[ids[i,g] for _,i,g,c in rows]]
        for a in selected:
            np.testing.assert_array_equal(a[:,:3],rows[:,1:])
        raw.append(selected)
    raw = np.stack(raw)
    return {'score':raw[...,6],'iou':raw[...,3],'classified':np.nan_to_num(raw[...,5])}


def fit(x,y,j):
    # CR1 sandwich. x[:,0] is the only coefficient being tested.
    n,k = x.shape
    images,groups = np.unique(j,return_inverse=True)
    assert np.linalg.matrix_rank(x)==k
    inv = np.linalg.inv(x.T@x)
    beta = inv@(x.T@y)
    sums = np.zeros((len(images),y.shape[1]))
    np.add.at(sums,groups,(x@inv[:,:1])*(y-x@beta))
    se = np.sqrt((sums**2).sum(0)*len(images)/(len(images)-1)*(n-1)/(n-k))
    return beta[0],se


def regressions(x,end):
    j,_,_,y = x['rows'].T
    boxes = x['boxes']
    size = np.log(boxes[:,2:]-boxes[:,:2]+1.)
    targets = outcomes(x['rows'])
    cls = np.eye(7)[y][:,np.unique(y)]
    base = np.column_stack([cls,size,size**2,targets['score'][:,0].T,targets['iou'][:,0].T])
    with (OUT/f'link_{end}.csv').open('w',newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['variant','stage','metric','view','outcome','model','control','n','beta','lo','hi'])
        for v in (1,2):
            for feature in ('inner','centered','local'):
                for stage in STAGES[1:]:
                    for metric in ('class_margin','auc','neighbors','id_margin','self_cos'):
                        a = x[f'{feature}_{stage}_{metric}']
                        changes = a[:,v]-a[:,0]
                        delta = changes[1]-changes[0]
                        if delta.std()<1e-7:
                            continue
                        z = (delta-delta.mean())/delta.std()
                        controls = [base,changes[0]]
                        if metric not in ('neighbors','self_cos'):
                            controls += [a[:,0].T]
                        design = np.column_stack([z,*controls])
                        out = []
                        for r in targets.values():
                            off,gift = 100*(r[:,v]-r[:,0])
                            out.extend([off,gift,gift-off])
                        dep = np.column_stack(out)
                        for ctrl in ('adjusted','within_image'):
                            xx,yy,jj = design,dep,j
                            if ctrl=='within_image':
                                # Remove image-specific changes, including degradation severity.
                                _,idx,count = np.unique(j,return_inverse=True,return_counts=True)
                                ok = count[idx]>1
                                def center(u):
                                    sums = np.zeros((len(count),u.shape[1]))
                                    np.add.at(sums,idx,u)
                                    return (u-(sums/count[:,None])[idx])[ok]
                                xx,yy,jj = center(design),center(dep),j[ok]
                                # Drop redundant indicators after demeaning.
                                cols = []
                                for k in range(xx.shape[1]):
                                    if np.linalg.matrix_rank(xx[:,cols+[k]],tol=1e-8)>len(cols):
                                        cols.append(k)
                                xx = xx[:,cols]
                            beta,se = fit(xx,yy,jj)
                            for k,(b,h) in enumerate(zip(beta,1.96*se)):
                                writer.writerow([feature,stage,metric,VIEWS[v],list(targets)[k//3],['off','gift','gift-off'][k%3],ctrl,len(jj),b,b-h,b+h])


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--end',type=int,default=996)
    end = p.parse_args().end
    with np.load(OUT/f'metrics_{end}.npz') as x:
        reduce_metrics(x,end)
        regressions(x,end)
