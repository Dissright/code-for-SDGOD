"""Matched source query outcomes, hard-negative ranking and localization quality."""
import csv
import numpy as np
from output_swap import IDS, OUT, VIEWS, load_data, stats
from cross_report import iou


def extract(items, pred):
    samples, backgrounds = [], []
    for j, (idx, x) in enumerate(zip(IDS, pred)):
        ann = items[idx][1][1]
        labels = ann['labels']
        ov = iou(x[0, :, :4], np.concatenate([ann['bboxes'], ann['bboxes_ignore']]))
        # Use 00 geometry for every branch, including the negative set.
        bg = ov.max(1, initial=0) < .1
        assert bg.any()
        scores = x[:, :, 4:]
        backgrounds.append(scores[:, bg].max(1))
        for g, c in enumerate(labels):
            same = np.flatnonzero(labels == c)
            owned = same[ov[:, same].argmax(1)] == g
            good = np.flatnonzero(owned & (ov[:, g] >= .5))
            if not len(good):
                continue
            q = good[scores[0, good].max(1).argmax()]
            s = scores[:, q]
            margin = s[:, c] - np.delete(s, c, axis=1).max(1)
            right = s.argmax(1) == c
            fg = scores[:, good, c].max(1)
            # Compare localization at the best scoring candidate on a common shortlist.
            close = np.flatnonzero(owned & (ov[:, g] >= .1))
            top = close[scores[:, close, c].argmax(1)]
            loc = ov[top, g]
            samples.append((j, c, margin, right, fg, loc, s[:, c], ov[q, g]))
    return (*map(np.array, zip(*samples)), np.stack(backgrounds))


def inversion(j, labels, fg, bg, w):
    # All different-image same-class pairs. Reweight BOTH images in each draw.
    n = len(bg)
    den = (w[:, j] * (n-w[:, j])).sum(1)
    result = []
    for k in range(3):
        bad = np.zeros((n, n))
        for c in range(7):
            sel = labels == c
            diff = bg[None, :, k, c] - fg[sel, k, None]
            np.add.at(bad, j[sel], (diff > 0) + .5*(diff == 0))
        np.fill_diagonal(bad, 0)
        result.append(100*((w@bad)*w).sum(1)/den)
    return np.stack(result, axis=1)


def main():
    items, _, raw, w = load_data()
    w = w.astype(float)
    rows = []
    for t, view in enumerate(VIEWS[1:3]):
        j, labels, margin, right, fg, loc, score, ov, bg = extract(items, raw[:, t][:, [0, 5, 6]])
        def emit(group, key, n, y):
            zero, a, b = y.T
            for name, r in zip(['00','0A','0B','B-A','A-0','B-0'], [zero,a,b,b-a,a-zero,b-zero]):
                rows.append([view, group, key, n, name, *stats(r)])
        def average(group, key, mask, values):
            per_image = np.zeros((len(IDS), 3))
            np.add.at(per_image, j[mask], values[mask])
            den = w @ np.bincount(j[mask], minlength=len(IDS))
            emit(group, key, int(mask.sum()), 100*(w@per_image)/np.where(den>0, den, np.nan)[:,None])
        for name, mask in [('all',labels>=0), ('noncar',labels!=2), ('car',labels==2)]:
            emit(name, 'bg_inversion', mask.sum(), inversion(j[mask], labels[mask], fg[mask], bg, w))
            for key, y in [('margin', margin), ('right', right), ('fg', fg), ('loc', loc),
                           ('loc_pass',loc>=.5), ('hard_bg', bg[j,:,labels])]:
                average(name, key, mask, y)
            # Within-class Pearson at a fixed query with fixed 00 coordinates.
            moments = np.zeros((len(IDS), 7, 3, 6))
            x = score.astype(float)
            y = np.broadcast_to(ov[:,None], x.shape).astype(float)
            z = np.stack([np.ones_like(x),x,y,x*x,y*y,x*y], axis=-1)
            np.add.at(moments, (j[mask], labels[mask]), z[mask])
            v = (w@moments.reshape(len(IDS),-1)).reshape(len(w),7,3,6)
            count, sx, sy, xx, yy, xy = np.moveaxis(v,-1,0)
            count = np.maximum(count,1)
            r = (xy-sx*sy/count).sum(1)/np.sqrt((xx-sx*sx/count).sum(1)*(yy-sy*sy/count).sum(1))
            emit(name, 'within_class_r', mask.sum(), r)
        for name, mask in [('both_right',right[:,1]&right[:,2]), ('both_wrong',~right[:,1]&~right[:,2]),
                           ('corrected',~right[:,1]&right[:,2]), ('broken',right[:,1]&~right[:,2]),
                           ('baseline_right',right[:,0]),('baseline_wrong',~right[:,0])]:
            average(name, 'margin', mask, margin)
            average(name, 'margin_contribution', labels>=0, margin*mask[:,None])
        np.testing.assert_allclose((margin[:,2]-margin[:,1]).mean()*100, [.151064,2.799925][t], atol=1e-5)
        for r in rows:
            if r[0]==view and r[4]=='B-A' and (r[1]=='all' or r[2]=='margin_contribution'):
                print(*r[:5], np.round(r[5:], 4))
    with (OUT/'output_quality.csv').open('w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['view','group','metric','n','contrast','value','lo','hi'])
        writer.writerows(rows)


if __name__ == '__main__':
    main()
