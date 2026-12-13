"""Paired bootstrap of size-binned AP and of the source-target gap per bin.

Model A and model B are compared on the same source images and the same
target images. Each replicate resamples source and target images
independently (shared by both models), and per size bin reports
  d_src  = AP_B(src) - AP_A(src)
  d_tgt  = AP_B(tgt) - AP_A(tgt)
  d_gap  = (AP_B(src) - AP_B(tgt)) - (AP_A(src) - AP_A(tgt))
  d_ret  = AP_B(tgt)/AP_B(src) - AP_A(tgt)/AP_A(src)
Bins, matching and averaging follow size_ap.py / eval_map: sqrt(area) on the
original image, legacy coordinates, 11-point AP, ground truth outside a bin
ignored, unmatched detections outside it not counted, mAP over classes that
have ground truth in the bin.
"""
import argparse
import pickle
from multiprocessing import Pool

import numpy as np

from mmdet.evaluation.functional.mean_ap import (average_precision,
                                                 tpfp_default)

FINE = [(32, 48), (48, 64), (64, 96), (96, 128), (128, 192), (192, 1e5)]
NAMES = ['32-48', '48-64', '64-96', '96-128', '128-192', '>192']
AREAS = [(lo ** 2, hi ** 2) for lo, hi in FINE]


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--a-src', required=True)
    p.add_argument('--b-src', required=True)
    p.add_argument('--a-tgt', nargs='+', required=True)
    p.add_argument('--b-tgt', nargs='+', required=True)
    p.add_argument('--a-name', default='A')
    p.add_argument('--b-name', default='B')
    p.add_argument('--iters', type=int, default=1000)
    p.add_argument('--seed', type=int, default=0)
    return p.parse_args()


def load(paths):
    out = dict(paths=[], results=[])
    for path in paths:
        with open(path, 'rb') as f:
            d = pickle.load(f)
        out['paths'] += d['paths']
        out['results'] += d['results']
        out['classes'] = d['classes']
    return out


def _image_tpfp(job):
    ann, dets = job
    rows = []
    for c, det in enumerate(dets):
        gt = ann['bboxes'][ann['labels'] == c]
        gt_ignore = ann['bboxes_ignore'][ann['labels_ignore'] == c]
        tp, fp = tpfp_default(det, gt, gt_ignore, 0.5, AREAS, True)
        areas = (gt[:, 2] - gt[:, 0] + 1) * (gt[:, 3] - gt[:, 1] + 1)
        ngt = np.array([((areas >= lo) & (areas < hi)).sum()
                        for lo, hi in AREAS])
        rows.append((det[:, -1], tp, fp, ngt))
    return rows


class Table:
    """Detections of one class and one size bin, sorted by score."""

    def __init__(self, img, score, tp, fp, num_gt):
        o = np.argsort(-score, kind='stable')
        self.img, self.tp, self.fp, self.num_gt = img[o], tp[o], fp[o], num_gt

    def ap(self, w):
        n_gt = float(np.dot(self.num_gt, w))
        if n_gt <= 0:
            return np.nan
        ww = w[self.img]
        keep = ww > 0
        ww = ww[keep]
        tp = np.cumsum(self.tp[keep] * ww)
        fp = np.cumsum(self.fp[keep] * ww)
        eps = np.finfo(np.float32).eps
        return float(average_precision(tp / max(n_gt, eps),
                                       tp / np.maximum(tp + fp, eps),
                                       '11points'))


def build(results, ncls, pool):
    per_image = pool.map(_image_tpfp, [(a, d) for _, a, d in results],
                         chunksize=64)
    tables = []
    for c in range(ncls):
        row = []
        for s in range(len(AREAS)):
            img, sc, tp, fp = [], [], [], []
            ngt = np.zeros(len(per_image))
            for i, rows in enumerate(per_image):
                score, t, f, g = rows[c]
                img.append(np.full(len(score), i))
                sc.append(score)
                tp.append(t[s])
                fp.append(f[s])
                ngt[i] = g[s]
            row.append(Table(np.concatenate(img), np.concatenate(sc),
                             np.concatenate(tp), np.concatenate(fp), ngt))
        tables.append(row)
    return tables


def bin_map(tables, w):
    ap = np.array([[t.ap(w) for t in row] for row in tables])  # cls x bin
    return np.nanmean(ap, axis=0)


def image_key(path):
    """Dumps from different repos differ in the data-root prefix only."""
    head, tail = path.split('/VOC2007/')
    return head.rstrip('/').split('/')[-1] + '/' + tail


def align(A, B, keep):
    idx = {image_key(p): i for i, p in enumerate(B['paths'])}
    ia = [i for i, r in enumerate(A['results']) if keep(r[0])]
    return ([A['results'][i] for i in ia],
            [B['results'][idx[image_key(A['paths'][i])]] for i in ia])


def ci(x):
    return np.nanpercentile(x, 2.5), np.nanpercentile(x, 97.5)


def main():
    args = parse_args()
    rng = np.random.default_rng(args.seed)
    As, Bs = load([args.a_src]), load([args.b_src])
    At, Bt = load(args.a_tgt), load(args.b_tgt)
    ncls = len(As['classes'])
    with Pool(16) as pool:
        ra, rb = align(As, Bs, lambda k: True)
        sa, sb = build(ra, ncls, pool), build(rb, ncls, pool)
        ns = len(ra)
        for dom in sorted({r[0] for r in At['results']}):
            ta_r, tb_r = align(At, Bt, lambda k, d=dom: k == d)
            ta, tb = build(ta_r, ncls, pool), build(tb_r, ncls, pool)
            nt = len(ta_r)
            one_s, one_t = np.ones(ns), np.ones(nt)
            full = dict(as_=bin_map(sa, one_s), bs=bin_map(sb, one_s),
                        at=bin_map(ta, one_t), bt=bin_map(tb, one_t))
            rec = {k: [] for k in ('src', 'tgt', 'gap', 'ret')}
            for _ in range(args.iters):
                ws = np.bincount(rng.integers(0, ns, ns), minlength=ns)
                wt = np.bincount(rng.integers(0, nt, nt), minlength=nt)
                ws, wt = ws.astype(float), wt.astype(float)
                a_s, b_s = bin_map(sa, ws), bin_map(sb, ws)
                a_t, b_t = bin_map(ta, wt), bin_map(tb, wt)
                rec['src'].append(b_s - a_s)
                rec['tgt'].append(b_t - a_t)
                rec['gap'].append((b_s - b_t) - (a_s - a_t))
                rec['ret'].append(b_t / b_s - a_t / a_s)
            rec = {k: np.array(v) for k, v in rec.items()}
            print(f'\n===== {dom}: {nt} target / {ns} source images, '
                  f'{args.iters} replicates, {args.b_name} - {args.a_name} '
                  f'=====')
            print(f'{"bin":>8} {"src":>13} {"tgt":>13} '
                  f'{"ret " + args.a_name:>12} {"ret " + args.b_name:>12} '
                  f'{"d_tgt 95% CI":>20} {"d_gap 95% CI":>20} '
                  f'{"d_ret 95% CI":>20}')
            for s, name in enumerate(NAMES):
                ra_ = full['at'][s] / full['as_'][s]
                rb_ = full['bt'][s] / full['bs'][s]
                cells = []
                for k, scale in (('tgt', 100), ('gap', 100), ('ret', 1)):
                    lo, hi = ci(rec[k][:, s])
                    fmt = '{:+.2f}' if scale == 100 else '{:+.3f}'
                    cells.append(
                        f'[{fmt.format(scale * lo)}, '
                        f'{fmt.format(scale * hi)}]')
                print(f'{name:>8} '
                      f'{100 * full["as_"][s]:5.1f}->{100 * full["bs"][s]:5.1f} '
                      f'{100 * full["at"][s]:5.1f}->{100 * full["bt"][s]:5.1f} '
                      f'{ra_:>12.3f} {rb_:>12.3f} '
                      + ' '.join(f'{c:>20}' for c in cells))


if __name__ == '__main__':
    main()
