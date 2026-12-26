"""Summarize paired counterfactual ranking results, keeping random seeds separate."""
import csv
import numpy as np
from quality_rank import OUT, DEST, NAMES, VIEWS, QUALITY, split


def read_one(v,k,r,ids,include_presence):
    file = f'v{v}_k{k}_r{r}.npz'
    with np.load(OUT/file) as z:
        np.testing.assert_array_equal(z['ids'],ids)
        t,q,f = z['table'],z['quality'],z['full']
        assert t.shape==(8,2,7,1001) and f.shape==(8,2,7,1)
        assert z['count'][:,0].sum()==4101
    results = {}
    def add(label,arr):
        for name, values in split(arr).items():
            for m,metric in enumerate(['voc','integral']):
                results[label+metric+'_'+name] = values[m]
    add('',t)
    add('unlimited_',f)
    results['budget_change'] = (t[7,0,:,:1]-t[0,0,:,:1])-(f[7,0]-f[0,0])
    for j,name in enumerate(QUALITY):
        for a,label in enumerate(('control_','learned_')):
            results[label+name] = q[a,j]
        results['delta_'+name] = q[1,j]-q[0,j]
    if include_presence:
        with np.load(OUT/('presence_'+file)) as z:
            np.testing.assert_array_equal(z['ids'],ids)
            a,b = z['metrics'],z['presence']
        err = np.abs(a[:,0]-t[[0,3,4,7],0])
        print('independent max abs error',v,k,r,err.max())
        np.testing.assert_array_equal(a[:,0],t[[0,3,4,7],0])
        ac = (a[2]-a[0]+a[3]-a[1])/2
        for j,name in enumerate(['all','annotated','valid']):
            results['two_way_across_'+name] = ac[j]
            results['two_way_total_'+name] = a[3,j]-a[0,j]
            if j:
                results['two_way_across_removed_'+name] = ac[0]-ac[j]
        for j,name in enumerate(['all','exclude_ignored_only']):
            results['presence_'+name] = b[1,j]-b[0,j]
        with np.load(OUT/('level_'+file)) as z:
            np.testing.assert_array_equal(z['ids'],ids)
            np.testing.assert_allclose(z['scores'][0],ac[0],atol=1e-9,rtol=0)
            for name in z.files:
                if name!='ids':
                    voc,continuous = z[name]
                    results['shift_voc_'+name] = voc
                    results['shift_integral_'+name] = continuous
        with np.load(OUT/('pair_'+file)) as z:
            np.testing.assert_array_equal(z['ids'],ids)
            wins = z['wins']
            assert wins.shape == (2,2,7,1001)
            results['pair_control'],results['pair_learned'] = wins.mean(0)
            results['pair_delta'] = results['pair_learned']-results['pair_control']
            for j,name in enumerate(('control','learned')):
                results['pair_delta_order_'+name] = wins[j,1]-wins[j,0]
    return results


def summarize(include_presence=True):
    with np.load(DEST/'stats.npz') as z:
        ids = z['ids']
    rows=[]
    groups = {}
    for k in (1,2,3):
        sources = []
        for r in (0,k):
            by_view = [read_one(v,k,r,ids,include_presence) for v in range(3)]
            sources.append({m:np.stack([y[m] for y in by_view]) for m in by_view[0]})
        merged = {m:np.stack([sources[0][m],sources[1][m],(sources[0][m]+sources[1][m])/2]) for m in sources[0]}
        groups[NAMES[k]]=merged
    groups['random_mean']={m:(groups[NAMES[2]][m]+groups[NAMES[3]][m])/2 for m in groups[NAMES[2]]}
    with (DEST/'summary.csv').open() as fp:
        ref = {(r['control'],r['metric'],r['view']):float(r['value']) for r in csv.DictReader(fp) if r['term']=='score'}
    for c,values in groups.items():
        for key,by_path in values.items():
            for label,vs in zip(['learned','control','mean'],by_path):
                for view,x in zip([*VIEWS,'low-clean','defocus-clean'],[*vs,vs[1]-vs[0],vs[2]-vs[0]]):
                    y = x.mean(0)
                    if label=='mean' and key in ('voc_total','integral_total'):
                        np.testing.assert_allclose(y[0],ref[c,'AP50' if key=='voc_total' else 'integral',view],atol=1e-7)
                    valid = y[1:][np.isfinite(y[1:])]
                    ci = np.percentile(valid,[2.5,97.5]) if len(valid) else [None,None]
                    loo = (x[:,0].sum()-x[:,0])/6
                    rows.append([c,label,view,key,y[0],*ci,len(valid),loo.min(),loo.max(),*x[:,0]])
    path = OUT/('summary.csv' if include_presence else 'decomposition.csv')
    with path.with_suffix('.tmp').open('w',newline='') as fp:
        w=csv.writer(fp)
        w.writerow(['control','boxes','view','metric','value','lo','hi','valid','loo_min','loo_max','bus','bike','car','motor','person','rider','truck'])
        w.writerows(rows)
    path.with_suffix('.tmp').replace(path)
    print('wrote',len(rows),path)


if __name__=='__main__':
    summarize()
