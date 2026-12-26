"""Summarize local gradient geometry and held-out detection responses."""
import csv
import itertools
import pickle
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[1]
sys.path.insert(0, str(OUT.parent/'query_stages'))
from errors import ap, label_detections

DOMAINS = ('clean', 'defocus', 'daytime_foggy', 'dusk_rainy', 'night_rainy', 'Night-Sunny')


def items():
    domains = defaultdict(list)
    for subset in ('clean', 'fdn', 'ns'):
        with (ROOT / f'work_dirs/size_gift/gift_{subset}.pkl').open('rb') as stream:
            d = pickle.load(stream)
        for path, (_, ann, _) in zip(d['paths'], d['results']):
            domains[Path(path).parents[2].name].append((Path(path), ann))
    rng = np.random.default_rng(8145)
    chosen = {}
    for domain, examples in domains.items():
        pick = sorted(rng.choice(len(examples), 80 if domain == 'clean' else 56, replace=False))
        chosen[domain] = [examples[i] for i in pick]
    chosen['defocus'] = chosen['clean']
    return [(dom, path, a) for dom in DOMAINS for path,a in chosen[dom]]


def write(rows, name):
    with (OUT/name).open('w', newline='') as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def cosine(values):
    num = (values[...,0,:]*values[...,1,:]).sum(-1)
    denom = (values**2).sum(-1).prod(-1)**.5
    return num/np.maximum(denom,1e-20)


def stats_by_layer(runs):
    layers = runs[0]['layer']
    g = np.stack([r['grads'] for r in runs])
    gi = np.concatenate([r['grad_images'] for r in runs])
    groups = [('all',8,24),('8–12',8,13),('13–17',13,18),('18–23',18,24)]
    groups.extend((str(k),k,k+1) for k in range(8,24))
    rows = []
    for name,start,end in groups:
        mask = (layers>=start)&(layers<end)
        vals = cosine(g[:,:,mask])
        vals_i = cosine(gi[:,:,mask])
        gg = g[:,:,mask].mean(0)
        same_task = []
        for k in range(2):
            same_task.append(np.mean([a@b/(np.linalg.norm(a)*np.linalg.norm(b))
                                      for a,b in itertools.combinations(g[:,k,mask],2)]))
        share = (g[:,:,mask]**2).sum((0,2))/(g**2).sum((0,2))
        rows.append(dict(blocks=name,norm_cls_share=share[0]**.5,norm_box_share=share[1]**.5,
                         mean_shard_cos=vals.mean(),min_shard_cos=vals.min(),max_shard_cos=vals.max(),
                         neg_shards=(vals<0).sum(),mean_cos_per_image=vals_i.mean(),
                         neg_images=(vals_i<0).sum(),pool_cos=cosine(gg),
                         between_batch_cls=same_task[0],between_batch_box=same_task[1],
                         **{f'cos_shard{i}':v for i,v in enumerate(vals)}))
    write(rows,'gradients.csv')


def ap50(pred, anns, subset):
    scores=defaultdict(list); tags=defaultdict(list); counts=np.zeros(7,int)
    for i in subset:
        p=pred[i]
        dets=[p[p[:,5]==c,:5] for c in range(7)]
        for c,s,t,n in label_detections(anns[i],dets):
            scores[c].append(s);tags[c].append(t);counts[c]+=n
    result=[]
    for c in np.flatnonzero(counts):
        s=np.concatenate(scores[c])
        t=np.concatenate(tags[c])[np.argsort(-s)]
        result.append(ap(t[t!=6]==0, counts[c]))
    return np.mean(result),len(result)


def rank_risk(pos,neg,image,labels):
    bad=0.
    total=0
    for c in np.unique(labels):
        use=labels==c
        v=neg[:,c].copy()
        valid=v>=0
        ordered=np.sort(v[valid])
        n=len(ordered)
        s=pos[use]
        upper=np.searchsorted(ordered,s,side='right')
        lower=np.searchsorted(ordered,s,side='left')
        cross=v[image[use]]
        bad+=(n-(upper+lower)*.5).sum()-((cross>s)+.5*(cross==s))[cross>=0].sum()
        total+=n*len(s)-valid[image[use]].sum()
    return 100*bad/max(total,1)


def output_stats(runs):
    ev=items()
    domains=np.array([d for d,_,_ in ev])
    anns=[a for _,_,a in ev]
    image=np.repeat(np.arange(len(anns)),[len(a['labels']) for a in anns])
    cls=np.concatenate([a['labels'] for a in anns])
    gt=np.concatenate([a['bboxes'] for a in anns])
    size=np.sqrt((gt[:,2:]-gt[:,:2]+1).prod(1))
    output=[]
    obj_rows=[]
    for m,run in enumerate(runs):
        vs=run['values']
        bgs=run['backgrounds']
        modes=list(run['modes'])
        # A fixed support for every direction and both radii within each replicate.
        robust=(vs[:,:,2]>=0).all(0) & (np.ptp(vs[:,:,3],axis=0)<=.05)
        for k,mode in enumerate(modes):
            arr=vs[k]
            pred=run['detections'][k]
            for domain in DOMAINS:
                img_indices=np.flatnonzero(domains==domain)
                val_obj=np.isin(image,img_indices)
                support=val_obj & robust
                local_img=image[support]-img_indices[0]
                risk=rank_risk(arr[support,2],bgs[k,img_indices],local_img,cls[support])
                best_correct=(arr[support,2]>arr[support,4]).mean()
                score,n_classes=ap50(pred,anns,img_indices)
                metrics=dict(mean_iou=arr[val_obj,0].mean(),
                             recall75=(arr[val_obj,0]>=.75).mean(),
                             recall50=(arr[val_obj,0]>=.5).mean(),
                             rank_risk_pp=risk, correct_topclass=best_correct, ap50=score)
                output.append(dict(shard=m,condition=mode,domain=domain,n_images=len(img_indices),
                                   n_gt=int(val_obj.sum()),rank_support=int(support.sum()),n_classes=n_classes,
                                   **metrics))
                for cat,selection in [('all',np.ones(len(cls),bool)),('small',size<48),('32–96',(size>=32)&(size<96))]:
                    sel=val_obj & selection
                    if mode=='original':
                        reference=np.zeros(sel.sum())
                    else:
                        reference=vs[0,sel,0]
                    for img_no in np.unique(image[sel]):
                        take=image[sel]==img_no
                        vals=arr[sel,0][take]
                        delta=vals if mode=='original' else vals-reference[take]
                        obj_rows.append(dict(shard=m,condition=mode,domain=domain,subset=cat,
                                             image=int(img_no),n=int(take.sum()),
                                             value_iou=float(vals.sum()),delta_iou=float(delta.sum())))
    write(output,'metrics.csv')
    write(obj_rows,'image_iou.csv')


if __name__=='__main__':
    runs=[dict(np.load(OUT/f'gift_{i}.npz')) for i in range(4)]
    for run in runs[1:]:
        np.testing.assert_array_equal(run['modes'],runs[0]['modes'])
        np.testing.assert_array_equal(run['layer'],runs[0]['layer'])
        np.testing.assert_array_equal(run['values'][0],runs[0]['values'][0])
        np.testing.assert_array_equal(run['detections'][0],runs[0]['detections'][0])
    stats_by_layer(runs)
    output_stats(runs)
