"""Evaluate fixed clean galleries against paired source queries. No fitting."""
import argparse
from pathlib import Path
import sys
import numpy as np

sys.path.insert(1, str(Path(__file__).resolve().parents[1]/'gift_contrast'))
from axes import ROOT, WORK, ORDER

OUT = WORK/'gift_relations'
STAGES = ['b7','b11','b15','b23','neck','encoder']
VIEWS = ['clean','low_contrast','defocus','color_cast']
REF = 384


def load(end):
    rows, boxes, pooled, checks = [], [], [], []
    for j in range(end):
        with np.load(WORK/f'gift_contrast/img_{j:04d}.npz') as meta:
            if not len(meta['gt']):
                continue
            with np.load(OUT/f'roi_{j:04d}.npz') as x:
                assert x['idx']==ORDER[j]==meta['idx']
                for k in ('gt','labels','views'):
                    np.testing.assert_array_equal(x[k],meta[k])
                np.testing.assert_array_equal(x['views'],VIEWS)
                rows.extend((j,ORDER[j],g,c) for g,c in zip(x['gt'],x['labels']))
                boxes.append(x['boxes'])
                pooled.append(x['z'])
                checks.extend(x['checks'])
    checks = np.asarray(checks)
    print('checks',len(checks),'max absolute differences',checks.max(axis=0))
    return np.array(rows),np.concatenate(boxes),np.concatenate(pooled,axis=4)


def unit(z):
    return z / np.maximum(1e-9,np.linalg.norm(z,axis=-1,keepdims=True))


def gallery(rows,boxes,ref):
    j,_,_,c = rows.T
    n = int((j<ref).sum())
    y = c[n:]
    # Geometry-only selection. Five independent gallery examples per class,
    # one per image within each class. No similarity or prediction used.
    size = np.log(boxes[:,2:]-boxes[:,:2]+1.)
    d = ((size[n:,None]-size[None,:n])**2).sum(2)
    idx = []
    for k in range(7):
        sel = np.flatnonzero(c[:n]==k)
        if len(np.unique(j[sel]))<5:
            raise ValueError('insufficient independent images for class '+str(k))
        order = sel[np.argsort(d[:,sel],axis=1,kind='stable')]
        q = np.stack([r[np.sort(np.unique(j[r],return_index=True)[1])[:5]] for r in order])
        idx.append(q)
    ids = np.stack(idx,1)
    print('gallery / query',n,len(y),np.bincount(c[:n]),np.bincount(y))
    return n,ids


def within(rows):
    j,_,_,c = rows.T
    groups = {}
    for i,pair in enumerate(zip(j,c)):
        groups.setdefault(pair,[]).append(i)
    a = np.full((len(c),max(map(len,groups.values()))-1),-1,dtype=int)
    for g in groups.values():
        if len(g)>1:
            for i in g:
                a[i,:len(g)-1] = [k for k in g if k!=i]
    return a


def metrics(z,n,labels,ids,peers):
    # z [view, object, dim]. Same model and feature space on both sides.
    x = unit(z)
    q = x[:,n:]
    self_sim = (q*q[:1]).sum(2)
    sim = q @ x[0,:n].T
    same_peer = np.full(self_sim.shape,-np.inf)
    for k in peers.T:
        ok = k>=0
        same_peer[:,ok] = np.maximum(same_peer[:,ok],(q[:,ok]*q[0,k[ok]]).sum(2))
    peer_gap = np.where(np.isfinite(same_peer),self_sim-same_peer,np.nan)
    neighbors = np.argpartition(-sim,9,axis=2)[:,:,:10]
    overlap = (neighbors[...,None]==neighbors[:1,:,None,:]).any(-1).mean(-1)
    selected = sim[:,np.arange(len(labels))[:,None,None],ids]
    own = selected[:,np.arange(len(labels)),labels]
    rival = selected[np.broadcast_to(labels[None,:,None,None]!=np.arange(7)[None,None,:,None],selected.shape)]
    rival = rival.reshape(len(x),len(labels),6,5)
    # Pairwise win rate and a seven-way average cosine readout.
    auc = (own[:,:,:,None,None]>rival[:,:,None,:,:]).mean((2,3,4))
    gap = own.mean(2)-rival.mean(3).max(2)
    retrieval = self_sim-sim.max(2)
    return dict(self_cos=self_sim, scene_margin=peer_gap, scene_top1=np.where(np.isnan(peer_gap),np.nan,peer_gap>0),
                id_margin=retrieval,id_top1=retrieval>0,neighbors=overlap,auc=auc,class_margin=gap,correct=gap>0)


def run(end,ref):
    rows,boxes,z = load(end)
    n,ids = gallery(rows,boxes,ref)
    peers = within(rows[n:])
    out = dict(rows=rows[n:],boxes=boxes[n:],gallery=rows[:n],idx=ids)
    for variant in ('inner','centered','local'):
        for s,stage in enumerate(STAGES):
            by_mode = []
            for m in range(2):
                a,b = z[:,m,s].transpose(1,0,2,3).astype('float32')
                if variant=='centered':
                    a -= a[0,:n].mean(0)
                if variant=='local':
                    a -= b
                by_mode.append(metrics(a,n,rows[n:,3],ids,peers))
            for k in by_mode[0]:
                v = np.stack([u[k] for u in by_mode]).astype(float)
                if s==0:
                    np.testing.assert_array_equal(v[0],v[1])
                out[f'{variant}_{stage}_{k}'] = v
            print(variant,stage,'defocus GIFT-off pp',*[f'{k}={100*np.nanmean(out[variant+"_"+stage+"_"+k][1,2]-out[variant+"_"+stage+"_"+k][0,2]):.2f}' for k in ('scene_top1','id_top1','neighbors','auc','correct')],flush=True)
    np.savez(OUT/f'metrics_{end}.npz',**out)


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--end',type=int,default=996)
    run(p.parse_args().end,REF)
