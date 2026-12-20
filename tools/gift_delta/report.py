"""Compare source AP and retention on the fixed 92-object cohort."""
import csv
import pickle
import sys
from pathlib import Path

import numpy as np
import torch

work = Path(__file__).resolve().parents[2] / 'work_dirs'
out = work / 'gift_delta'
prev = work / 'gift_transfer'
sys.path.insert(0, str(work / 'scale_swap'))
from ap_stats import bootstrap
sys.path.insert(0, str(work / 'paired_ranking'))
from measure import iou

with (work / 'size_gift/gift_clean.pkl').open('rb') as f:
    dump = pickle.load(f)
items = sorted(zip(dump['paths'], dump['results']), key=lambda row: Path(row[0]).name)
n = len(items)
first = np.sort(np.random.default_rng(20261129).choice(n, 256, replace=False))
rest = np.setdiff1d(np.arange(n), first)
order = np.r_[first, rest]
pilot = '--pilot' in sys.argv
idx = first if pilot else np.arange(n)
weights = np.ones((1001, n), dtype='int32')
weights[1:] = np.random.default_rng(891).multinomial(n, np.full(n, 1/n), size=1000)
raw = np.zeros((n, 2, 3, 900, 11), dtype='float32')
for offset in range(0, len(idx), 16):
    with np.load(out / f'part_{offset:04d}.npz') as p:
        np.testing.assert_array_equal(p['idx'], order[offset:offset+16])
        raw[p['idx']] = p['raw']
ref = np.load(work / 'paired_ranking/gift.npy', mmap_mode='r')
img, gt, y = np.load(prev / 'gift.npz')['rec'][0, :, :3].astype(int).T
left, right = (np.load(prev / (name+'_cls.npy')) for name in ('off', 'gift'))
valid = np.isfinite(left+right).all((1, 2))
clean_ok = np.isfinite(left[:, 0]+right[:, 0]).all(1)
cases = clean_ok & (left[:, 0, 0] != y) & (right[:, 0, 0] == y)
keep = valid & cases
assert keep.sum() == 92
keep &= np.isin(img, idx)
cases &= np.isin(img, idx)


def unpack(x):
    scores, k = torch.from_numpy(x[:, 4:].copy()).flatten().topk(300)
    k = k.numpy()
    return np.column_stack([x[k//7, :4], scores.numpy(), k%7]).astype('float32')


def retention(data, cohort=keep):
    # Keep the original cohort even if the intervention loses a candidate.
    hits = []
    missing = 0
    for i, g, c in zip(img[cohort], gt[cohort], y[cohort]):
        ann = items[i][1][1]
        x = data[i]
        ov = iou(x[:, :4], ann['bboxes'])
        same = np.flatnonzero(ann['labels'] == c)
        ok = (same[ov[:, same].argmax(1)] == g) & (ov[:, g] >= .5)
        missing += int(not ok.any())
        scores = x[ok, 4:]
        hits.append(ok.any() and scores.argmax() % 7 == c)
    return np.array(hits), missing


def evaluate(data):
    boxes = {i: unpack(data[i]) for i in idx}
    def split(ids):
        return bootstrap(boxes, items, ids, np.ones((1, len(ids)), 'int32')).mean()
    sub = [split(first)] if pilot else [split(first), split(rest)]
    ap = np.array(sub) if pilot else bootstrap(boxes, items, idx, weights).mean(0)
    return ap, sub, *retention(data)


def contrast(a, b):
    d = a-b
    return [d[0]] if pilot else [d[0], *np.percentile(d[1:], [2.5, 97.5])]


with (out / ('pilot.csv' if pilot else 'report.csv')).open('w', newline='') as f:
    writer = csv.writer(f)
    header = ['view', 'method', 'AP50', 'first256'] + ([] if pilot else ['rest740'])
    header += ['cohort', 'correct', 'rescued', 'lost', 'missing']
    for name in ('gift', 'aligned'):
        header += ['vs_'+name] + ([] if pilot else ['lo_'+name, 'hi_'+name])
    writer.writerow(header)
    for t, view in enumerate(('low_contrast', 'defocus')):
        clean_results = []
        for k, name in enumerate(('gift', 'aligned', 'shifted', 'generic')):
            data = ref[:, t+1] if k == 0 else raw[:, t, k-1]
            clean_results.append(retention(data, cases)[0])
            if not pilot and k == 0:
                cached = np.load(prev / 'gift.npz')
                ap = cached['ap'][t+1].mean(0)
                sub = cached['sub'][t+1].mean(1)
                hits, missing = retention(ref[:, t+1])
                assert hits.sum() == (82, 43)[t]
            else:
                ap, sub, hits, missing = evaluate(data)
            if k == 0:
                baseline, initial = ap, hits
            if k == 1:
                aligned = ap
            row = [view, name, ap[0], *sub, len(hits), hits.sum(), (hits & ~initial).sum(),
                   (initial & ~hits).sum(), missing, *contrast(ap, baseline)]
            if k:
                row.extend(contrast(ap, aligned))
            else:
                row.extend(['']*(1 if pilot else 3))
            writer.writerow(row)
            print(view, name, round(ap[0], 3), hits.sum(), flush=True)
        if not pilot:
            with (out / f'{view}_cases.csv').open('w', newline='') as case_file:
                cw = csv.writer(case_file)
                cw.writerow(['image', 'gt', 'label', 'old_cohort', 'gift', 'aligned', 'shifted', 'generic'])
                cw.writerows(zip(img[cases], gt[cases], y[cases], keep[cases].astype(int),
                                 *np.array(clean_results, dtype=int)))
