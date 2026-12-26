"""Compare winner scores to the most spatially similar box in the other branch."""
import csv
import pickle
import sys
from pathlib import Path
import numpy as np
from relations import OUT, WORK, VIEWS
sys.path.insert(0,str(WORK/'paired_ranking'))
from measure import iou


def main():
    rows = np.load(OUT/'rivals_996.npz')['rows']
    rows = rows[rows[:,0]>=432]
    with (WORK/'size_gift/gift_clean.pkl').open('rb') as f:
        items = pickle.load(f)
    items = sorted(zip(items['paths'],items['results']),key=lambda x:Path(x[0]).name)
    samples = {i:np.flatnonzero(rows[:,1]==i) for i in np.unique(rows[:,1])}
    obs = np.full((2,len(rows),10),np.nan)
    for path in sorted((WORK/'gift_delta').glob('part_*.npz')):
        with np.load(path) as f:
            ids,raw = f['idx'],f['raw']
        for i,views in zip(ids,raw):
            if i not in samples:
                continue
            ann = items[i][1][1]
            for v,t in enumerate(views):
                a,b = t[0],t[2]
                oa,ob = [iou(x[:,:4],ann['bboxes']) for x in (a,b)]
                for k in samples[i]:
                    g,c = rows[k,2:]
                    def select(x,ov):
                        same = np.flatnonzero(ann['labels']==c)
                        valid = (same[ov[:,same].argmax(1)]==g)&(ov[:,g]>=.5)
                        return x[valid]
                    x,y = select(a,oa),select(b,ob)
                    if not len(x) or not len(y):
                        continue
                    u,w = [q[:,4:].max(1).argmax() for q in (x,y)]
                    overlap = iou(x[:,:4],y[:,:4])
                    p,r = overlap[:,w].argmax(),overlap[u].argmax()
                    s,h = x[:,4+c],y[:,4+c]
                    # Swap which branch supplies the location and average both orders.
                    delta = h[w]-s[u]
                    near = .5*((h[w]-s[p])+(h[r]-s[u]))
                    choice = .5*((h[w]-h[r])+(s[p]-s[u]))
                    assert abs(delta-near-choice)<1e-6
                    def slack(tol):
                        ix = overlap[:,w]>=overlap[p,w]-tol
                        iy = overlap[u]>=overlap[u,r]-tol
                        sx = x[ix][x[ix,4:].max(1).argmax(),4+c]
                        sy = y[iy][y[iy,4:].max(1).argmax(),4+c]
                        return .5*((h[w]-sx)+(sy-s[u]))
                    obs[v,k] = [overlap[u,w],overlap[p,w],overlap[u,r],delta,near,choice,
                                h[w]-s[p],h[r]-s[u],slack(.01),slack(.02)]
    n = 996-432
    weights = np.vstack([np.ones(n),np.random.default_rng(903).multinomial(n,np.full(n,1/n),size=1000)])
    with (OUT/'matched.csv').open('w',newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['view','group','filter','n','metric','value','lo','hi'])
        for v,a in enumerate(obs):
            valid = np.isfinite(a).all(1)
            for group,sel in [('all',valid),('noncar',valid&(rows[:,3]!=2))]:
                for name,ok in [('all',sel),('matched90',sel&(a[:,1:3].min(1)>=.90)),
                                ('winner90',sel&(a[:,0]>=.90)),('below90',sel&(a[:,0]<.90))]:
                    w = weights[:,rows[ok,0]-432]
                    vals = 100*(w@a[ok])/w.sum(1,keepdims=True)
                    for key,z in zip(['overlap','to_generic','to_aligned','total','matched','selection','at_generic','at_aligned','slack01','slack02'],vals.T):
                        writer.writerow([VIEWS[v+1],group,name,ok.sum(),key,z[0],*np.percentile(z[1:],[2.5,97.5])])
                    if group=='all':
                        print(VIEWS[v+1],name,ok.sum(),vals[0].round(2))


if __name__=='__main__':
    main()
