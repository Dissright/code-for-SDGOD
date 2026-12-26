"""Summarize transitions per GT and verify the sampled replay against both prediction dumps."""
import csv
import pickle
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

out=Path(__file__).resolve().parent
root=out.parents[1]
keys=['A','B','L6','D_any','D_class']
names=['A','B','C','D_any','D_class']


def verify(model,rows):
    by_image=defaultdict(list)
    for r in rows:
        by_image[r['domain'],r['image']].append(r)
    prev=0
    matched=0
    folder='size_gift' if model=='gift' else 'size_12ep'
    for split in ('clean','fdn','ns'):
        with (root/f'work_dirs/{folder}/{model}_{split}.pkl').open('rb') as f:
            d=pickle.load(f)
        for path,(_,ann,dets) in zip(d['paths'],d['results']):
            p=Path(path)
            rr=by_image.get((p.parents[2].name,p.name))
            if rr is None:
                continue
            assert len(rr)==len(ann['labels'])
            for r in rr:
                gt_idx=int(r['gt'])
                label=ann['labels'][gt_idx]
                gt=ann['bboxes'][gt_idx]
                assert int(r['label'])==label
                boxes=dets[label][:,:4]
                area=np.maximum(0,np.minimum(boxes[:,2:],gt[2:])-np.maximum(boxes[:,:2],gt[:2])).prod(1)
                union=(gt[2:]-gt[:2]).prod()+(boxes[:,2:]-boxes[:,:2]).prod(1)-area
                orig=(area/np.maximum(union,1e-9)).max(initial=0)>=.5
                matched+=(orig==(float(r['D_class'])>=.5))
                prev+=1
    assert prev==sum(len(v) for (domain,_),v in by_image.items() if domain not in ('low_contrast','defocus'))
    print('replay',model,matched,prev,round(100*matched/prev,3))


def write(name,rows):
    with (out/name).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)


def main():
    summed=[]
    object_keys=None
    aligned=defaultdict(dict)
    for model in ('base','gift'):
        with (out/f'{model}_objects.csv').open() as f:
            rows=list(csv.DictReader(f))
        indices={(r['domain'],r['image'],r['gt'],r['label'],r['size']) for r in rows}
        assert len(indices)==len(rows)
        if object_keys is not None:
            assert object_keys==indices
        object_keys=indices
        verify(model,rows)
        groups=defaultdict(list)
        for r in rows:
            size=float(r['size'])
            name='32-48' if size<48 else '48-96' if size<96 else '96+'
            for group in ('all',name):
                groups[r['domain'],group].append(r)
            if r['domain'] in ('clean','defocus','low_contrast'):
                aligned[model,r['image'],r['gt']][r['domain']]=r
        for (domain,size),items in groups.items():
            z=np.array([[float(r[k])>=.5 for k in keys] for r in items])
            a,b,c,d,e=z.T
            assert not (b&~a).any() and not (d&~c).any() and not (e&~d).any()
            info=dict(model=model,domain=domain,size=size,objects=len(items),
                      images=len({r['image'] for r in items}))
            for col,v in zip(names,z.T):
                info[col]=int(v.sum())
            for col,v in [('selection_loss',a&~b),('decoder_loss',b&~c),('decoder_recovery',~b&c),
                          ('truncation',c&~d),('label_only',d&~e),('final_missed',~e)]:
                info[col]=int(v.sum())
            summed.append(info)
    write('stage_summary.csv',summed)
    transition=defaultdict(Counter)
    for (m,i,g),by_view in aligned.items():
        clean=by_view['clean']
        if float(clean['D_class'])<.5:
            continue
        for v in ('defocus','low_contrast'):
            r=by_view[v]
            a,b,c,d,e=[float(r[k])>=.5 for k in keys]
            if float(r['size'])<48:
                bucket='32-48'
            elif float(r['size'])<96:
                bucket='48-96'
            else:
                bucket='96+'
            for key in (bucket,'all'):
                cnt=transition[m,v,key]
                cnt['eligible']+=1
                if not e:
                    if d: reason='wrong_label_only'
                    elif c: reason='filtered'
                    elif b: reason='decoder'
                    elif a: reason='selection'
                    else: reason='no_dense_box'
                    cnt[reason]+=1
    write('paired_failures.csv',[
        dict(model=m,view=v,size=s,**{k:cnt[k] for k in ('eligible','no_dense_box','selection','decoder','filtered','wrong_label_only')})
        for (m,v,s),cnt in sorted(transition.items())])

if __name__=='__main__':
    main()
