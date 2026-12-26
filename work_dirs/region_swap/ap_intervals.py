"""Bootstrap contrasts for image-set mAP of the localized intervention."""
import csv
import sys

import numpy as np
from region_metrics import CONDITIONS,predictions,samples,out,save

sys.path.append(str(out.parent/'scale_swap'))
from ap_stats import bootstrap

data=np.load(out/'regions.npz')['index']
items=samples()
older=set(np.random.default_rng(20261129).choice(len(items),256,replace=False))
with (out/'ap.csv').open() as f:
    references={(r['model'],r['split'],int(r['scheme']),r['cond'],int(r['category'])):float(r['ap'])
                for r in csv.DictReader(f) if r['ap']}
rows=[]
for model in ('gift','base'):
    _,detect,_=predictions(model,data)
    for split,want in [('main740',False),('repeat256',True)]:
        for scheme,local in enumerate(CONDITIONS):
            ids=np.flatnonzero((data[:,2]==scheme)&np.array([(int(i) in older)==want for i in data[:,0]]))
            n=len(ids)
            ids_sorted=ids[np.argsort(data[ids,0])]
            images=data[ids_sorted,0].astype(int)
            weights=np.ones((801,n),dtype='int32')
            weights[1:]=np.random.default_rng(442).multinomial(n,np.full(n,1./n),size=800)
            # Bootstrap takes local indices into its prediction and annotation lists.
            local_items=[items[i] for i in images]
            names=('blur','full_L15',*local)
            vals={}
            for v,name in enumerate(names):
                ap=bootstrap(detect[ids_sorted,v],local_items,np.arange(n),weights)
                for c in range(7):
                    key=(model,split,scheme,name,c)
                    if key in references:
                        np.testing.assert_allclose(ap[c,0],references[key],atol=1e-5)
                vals[name]=np.nanmean(ap,axis=0)
            contrasts=[(name,'blur') for name in names[1:]]
            contrasts += [('local','remote')] if scheme==1 else [('edge','interior'),('edge','near_background')]
            for a,b in contrasts:
                d=vals[a]-vals[b]
                lo,hi=np.percentile(d[1:],[2.5,97.5])
                rows.append(dict(model=model,split=split,scheme=scheme,n=n,a=a,b=b,
                                 mean_a=vals[a][0],mean_b=vals[b][0],delta=d[0],lo=lo,hi=hi))
save('ap_contrasts',rows)
