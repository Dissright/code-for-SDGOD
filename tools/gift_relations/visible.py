"""Measure which perturbations can pass directly through each frozen neck projection."""
import argparse
import csv
import numpy as np
import torch
from relations import load,OUT,ROOT,REF,STAGES,VIEWS


def projections():
    state = torch.load(ROOT.parent/'GIFT/weights/gift_detr_dwd.pth',map_location='cpu')['state_dict']
    pretrained = torch.load(ROOT/'checkpoints/dinov2_converted_640.pth',map_location='cpu')
    assert all(torch.equal(v,state['backbone.'+k]) for k,v in pretrained.items())
    print('identical pretrained tensors',len(pretrained))
    weights = []
    for s in range(4):
        w = state[f'neck.convs.{s}.conv.weight'][:,:,0,0].double().numpy()
        q = np.linalg.qr(w.T,mode='reduced')[0]
        assert np.linalg.matrix_rank(w)==256
        assert np.linalg.norm(w-(w@q)@q.T)<1e-10*np.linalg.norm(w)
        weights.append((q.astype('float32'),w.T.astype('float32')))
    return weights


def energy(z):
    return np.einsum('...d,...d->...',z,z,dtype='float64')


def channels(z,n,s,weights):
    x = z[:,:,s,0].astype('float32')
    # Clean spread is defined relative to the reference-set clean mean.
    dif = x[:,:,n:]-x[:1,:,n:]
    dif[0] = x[0,:,n:]-x[0,:,:n].mean(1,keepdims=True)
    q,w = weights[s]
    full = energy(dif)
    row = energy(dif@q)
    assert (full>=row).all()
    return {'all':full,'row':row,'null':full-row,'conv':energy(dif@w)}


def estimates(rows,z,n,weights,end,ref):
    j = rows[n:,0]-ref
    rng = np.random.default_rng(822)
    count = end-ref
    w = np.vstack([np.ones(count),rng.multinomial(count,np.full(count,1/count),size=1000)])[:,j]
    with (OUT/f'visible_{end}.csv').open('w',newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['stage','view','component','stat','off','gift','diff','lo','hi'])
        for s in range(4):
            e = channels(z,n,s,weights)
            total = {k:(w@v.reshape(8,-1).T).reshape(len(w),4,2) for k,v in e.items()}
            for name,v in total.items():
                for stat,vals in [('drift_over_spread',v/v[:,:1]),('fraction',v/total['all'])]:
                    if stat=='fraction' and name!='row':
                        continue
                    for t,view in enumerate(VIEWS):
                        if t==0 and stat!='fraction':
                            continue
                        a = 100*vals[:,t]
                        d = a[:,1]-a[:,0]
                        line = [STAGES[s],view,name,stat,*a[0],d[0],*np.percentile(d[1:],[2.5,97.5])]
                        writer.writerow(line)
                        if t==2 or t==0:
                            print(*line[:4],*np.round(line[4:],2))


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--end',type=int,default=996)
    p.add_argument('--ref',type=int,default=REF)
    a = p.parse_args()
    assert a.end>a.ref and (a.end!=996 or a.ref==REF)
    rows,_,z = load(a.end)
    estimates(rows,z,np.count_nonzero(rows[:,0]<a.ref),projections(),a.end,a.ref)
