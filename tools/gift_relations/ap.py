"""Seven-class VOC AP50 on the entire query split, before ROI filtering."""
import csv
import pickle
import numpy as np
from relations import WORK, ORDER, OUT, REF, VIEWS
from detection import bootstrap, top300


def main():
    with (WORK/'size_gift/gift_clean.pkl').open('rb') as f:
        dump = pickle.load(f)
    items = sorted(zip(dump['paths'],dump['results']),key=lambda x:x[0].split('/')[-1])
    ids = ORDER[REF:]
    n = len(ids)
    w = np.ones((1001,n),dtype='int32')
    w[1:] = np.random.default_rng(632).multinomial(n,np.full(n,1/n),size=1000)
    print('GT counts',np.bincount(np.concatenate([items[i][1][1]['labels'] for i in ids])))
    ref = np.load(WORK/'paired_ranking/gift.npy',mmap_mode='r')
    preds = {'gift':{i:ref[i] for i in ids},'off':{},'aligned':{},'shift':{},'generic':{}}
    for task in ['gift_transfer','gift_delta']:
        for p in sorted((WORK/task).glob('part_*.npz')):
            with np.load(p) as f:
                for i,x in zip(f['idx'],f['raw']):
                    if i not in preds['gift']:
                        continue
                    if task=='gift_transfer':
                        preds['off'][i] = x[0].copy()
                    else:
                        for k,key in enumerate(['aligned','shift','generic']):
                            preds[key][i] = x[:,k].copy()
    with (OUT/'ap.csv').open('w',newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['view','contrast','estimate','lo','hi',*dump['classes']])
        for v in range(3):
            scores = {}
            for key,by_image in preds.items():
                t = v if key in ('gift','off') else v-1
                if t<0:
                    continue
                boxes = {i:top300(by_image[i][t]) for i in ids}
                scores[key] = bootstrap(boxes,items,ids,w)
            scores['gift-off'] = scores['gift']-scores['off']
            if v==0:
                clean = scores['gift-off']
            else:
                scores['interaction'] = scores['gift-off']-clean
                for i,j in [('aligned','gift'),('generic','gift'),('aligned','generic'),('aligned','shift')]:
                    scores[i+'-'+j] = scores[i]-scores[j]
            for k,a in scores.items():
                y = a.mean(0)
                line = [VIEWS[v],k,y[0],*np.nanpercentile(y[1:],[2.5,97.5])]
                writer.writerow([*line,*a[:,0]])
                print(*line[:2],np.round(line[2:],2),flush=True)


if __name__=='__main__':
    main()
