"""Observational link between changes in the contrast axis and matched detection scores."""
import argparse
import csv
import pickle
from pathlib import Path

import numpy as np

from axes import WORK, OUT, PILOT, ORDER, read, axis


def slope(design, outcomes, images):
    # Cluster sandwich (CR1), one cluster per image. Report coefficients in score points.
    n, k = design.shape
    n_img = images.max()+1
    bread = np.linalg.inv(design.T @ design)
    beta = bread @ (design.T @ outcomes)
    residual = outcomes-design @ beta
    leverage = design @ bread[:, :2]
    sums = np.zeros((n_img, 2, outcomes.shape[1]))
    np.add.at(sums, images, leverage[:, :, None]*residual[:, None])
    se = np.sqrt((sums**2).sum(0) * n_img/(n_img-1) * (n-1)/(n-k))
    return beta[:2], se


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--end', type=int, default=len(ORDER))
    args = p.parse_args()
    with (WORK/'size_gift/gift_clean.pkl').open('rb') as f:
        dump = pickle.load(f)
    items = sorted(zip(dump['paths'], dump['results']), key=lambda row: Path(row[0]).name)
    cached = [np.load(WORK/f'gift_transfer/{k}.npz')['rec'] for k in ('gift', 'diag')]
    keys = {(int(i), int(g)): j for j, (i, g) in enumerate(cached[0][0, :, :2])}
    u = axis()
    samples = [d for d in map(read, range(args.end)) if len(d['gt'])]
    def contrast(d):
        return (d['coords'][:, :, 0]-d['coords'][:, :, 1]).astype(float)
    pilot_ids = set(ORDER[:PILOT])
    clean = np.concatenate([contrast(d)[:, 0] for d in samples if int(d['idx']) in pilot_ids], 1)
    norm = np.linalg.norm(clean.mean(1), axis=-1)
    axis_score = np.einsum('pnd,pd->pn', clean, u)
    orth_scale = np.sqrt(np.square(clean-axis_score[..., None]*u[:, None]).sum(-1).mean(1))
    test = [d for d in samples if int(d['idx']) not in pilot_ids]
    x = np.concatenate([contrast(d) for d in test], axis=2)
    signed = np.einsum('pvnd,pd->pvn', x, u)
    rest = x-signed[..., None]*u[:, None, None]
    a = (signed/norm[:, None, None]).mean(0)
    r = (np.linalg.norm(rest, axis=-1)/orth_scale[:, None, None]).mean(0)
    rows = [(int(d['idx']), g, c) for d in test for g, c in zip(d['gt'], d['labels'])]
    idx = [keys[i, g] for i, g, _ in rows]
    images = np.unique(np.array(rows)[:, 0], return_inverse=True)[1]
    boxes = np.stack([items[i][1][1]['bboxes'][g] for i, g, _ in rows]).astype(float)
    size = np.log(boxes[:, 2:]-boxes[:, :2]+1)
    labels = np.eye(7)[np.array(rows)[:, 2]]
    labels = labels[:, labels.any(0)]  # includes intercept via the class indicators
    for z in cached:
        for v in range(3):
            np.testing.assert_array_equal(z[v, idx, :3], rows)
    g, d = [z[:, idx, 6] for z in cached]
    base = np.column_stack([labels, size, size**2, a[0], r[0], g[0], d[0]])
    print('images, GT', images.max()+1, len(rows))
    with (OUT/f'link_{args.end-PILOT}.csv').open('w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['view', 'component', 'outcome', 'beta', 'lo', 'hi'])
        for v, name in [(1, 'low_contrast'), (2, 'defocus')]:
            da = a[v]-a[0]
            dr = r[v]-r[0]
            regressors = np.column_stack([da/da.std(), dr/dr.std(), base])
            dg, dd = g[v]-g[0], d[v]-d[0]
            beta, se = slope(regressors, 100*np.column_stack([dg, dd, dg-dd]), images)
            for j, key in enumerate(('axis', 'rest_norm')):
                for k, target in enumerate(('full', 'scale', 'full-scale')):
                    b, h = beta[j,k], 1.96*se[j,k]
                    w.writerow([name, key, target, b, b-h, b+h])
                    print(name, key, target, *(round(v, 3) for v in (b, b-h, b+h)))


if __name__ == '__main__':
    main()
