"""Sensitivity audit for person detections overlapping ignored person annotations."""
from audit import MODELS, ap, collection, metadata, read, save_csv, sorted_records

def main():
    rows=[]
    for split in ('clean','fdn','ns'):
        for model in MODELS:
            dump,classes=read(model,split)
            cls=classes.index('person')
            for (domain,cat),recs in collection(dump,classes).items():
                if cat!='person':
                    continue
                scores,tags,imgs,locs,n_gt=sorted_records(recs)
                cases=(tags==5).nonzero()[0]
                near_ignored=[]
                for rank in cases:
                    path=recs[imgs[rank]][0]
                    _,ann,dets=dump[path]
                    if cls not in ann['labels_ignore']:
                        continue
                    m=metadata(dets[cls][locs[rank]],ann,cls,5,classes)
                    near_ignored.append((rank,m['contains_same_ignored']>0))
                restore={rank for rank,contain in near_ignored if contain}
                orig=ap(tags==0,n_gt)
                rows.append(dict(model=model,domain=domain,person_gt=n_gt,ap=orig,
                                 overlap_count=len(restore),top100_overlap=sum(r in restore for r in cases[:100]),
                                 remove_overlap_gain=ap((tags==0)[[r not in restore for r in range(len(tags))]],n_gt)-orig,
                                 all_background_gain=ap((tags==0)[tags!=5],n_gt)-orig))
            print(model,split,'done',flush=True)
    save_csv('person_ignore.csv',rows)

if __name__=='__main__':
    main()
