"""Paired image-level bootstrap of the per-domain VOC mAP difference.

Both dumps come from ``dump_preds.py``. TP/FP matching in VOC evaluation is
done per image, so it is computed once with the evaluator's own
``tpfp_default``. A bootstrap replicate then only assigns each image a
multiplicity, and AP follows from weighted cumulative sums over detections
pre-sorted by score, which equals running ``eval_map`` on the resampled
image list. Both models share every replicate, so the interval is for the
paired difference.

This captures test-set sampling noise only; it says nothing about the spread
across training seeds.
"""
import argparse
import pickle
from multiprocessing import Pool

import numpy as np

from mmdet.evaluation.functional.mean_ap import (average_precision,
                                                 tpfp_default)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--a', nargs='+', required=True, help='reference dumps')
    p.add_argument('--b', nargs='+', required=True, help='compared dumps')
    p.add_argument('--a-name', default='baseline')
    p.add_argument('--b-name', default='dirbank')
    p.add_argument('--iters', type=int, default=2000)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--common-min-gt', type=int, default=500)
    p.add_argument('--out', default=None)
    return p.parse_args()


def load(paths):
    out = dict(paths=[], results=[])
    for path in paths:
        with open(path, 'rb') as f:
            d = pickle.load(f)
        out['paths'] += d['paths']
        out['results'] += d['results']
        for k in ('classes', 'eval_mode', 'iou_thr'):
            out[k] = d[k]
    return out


def _image_tpfp(job):
    ann, dets, iou_thr = job
    rows = []
    for c, det in enumerate(dets):
        gt = ann['bboxes'][ann['labels'] == c]
        gt_ignore = ann['bboxes_ignore'][ann['labels_ignore'] == c]
        tp, fp = tpfp_default(det, gt, gt_ignore, iou_thr, None, True)
        rows.append((det[:, -1], tp[0], fp[0], gt.shape[0]))
    return rows


class ClassTable:
    """All detections of one class over a domain, sorted by score."""

    def __init__(self, img, score, tp, fp, num_gt):
        order = np.argsort(-score, kind='stable')
        self.img = img[order]
        self.tp = tp[order]
        self.fp = fp[order]
        self.num_gt = num_gt

    def ap(self, weight, eval_mode):
        n_gt = float(np.dot(self.num_gt, weight))
        if n_gt <= 0:
            return None
        w = weight[self.img]
        keep = w > 0
        w = w[keep]
        tp = np.cumsum(self.tp[keep] * w)
        fp = np.cumsum(self.fp[keep] * w)
        eps = np.finfo(np.float32).eps
        recall = tp / max(n_gt, eps)
        precision = tp / np.maximum(tp + fp, eps)
        return float(average_precision(recall, precision, eval_mode))


def build_tables(results, num_classes, iou_thr, pool):
    jobs = [(ann, dets, iou_thr) for _, ann, dets in results]
    per_image = pool.map(_image_tpfp, jobs, chunksize=64)
    tables = []
    for c in range(num_classes):
        img, score, tp, fp = [], [], [], []
        num_gt = np.zeros(len(per_image))
        for i, rows in enumerate(per_image):
            s, t, f, g = rows[c]
            img.append(np.full(len(s), i))
            score.append(s)
            tp.append(t)
            fp.append(f)
            num_gt[i] = g
        tables.append(ClassTable(np.concatenate(img), np.concatenate(score),
                                 np.concatenate(tp), np.concatenate(fp),
                                 num_gt))
    return tables


def aps(tables, weight, eval_mode):
    out = [t.ap(weight, eval_mode) for t in tables]
    return np.array([np.nan if v is None else v for v in out])


def ci(x):
    return np.percentile(x, 2.5), np.percentile(x, 97.5)


def main():
    args = parse_args()
    A, B = load(args.a), load(args.b)
    classes = A['classes']
    eval_mode, iou_thr = A['eval_mode'], A['iou_thr']
    rng = np.random.default_rng(args.seed)
    summary = {}

    b_index = {p: i for i, p in enumerate(B['paths'])}
    assert set(b_index) == set(A['paths']), 'dumps cover different images'

    domains = sorted({r[0] for r in A['results']})
    with Pool(16) as pool:
        for dom in domains:
            ia = [i for i, r in enumerate(A['results']) if r[0] == dom]
            ib = [b_index[A['paths'][i]] for i in ia]
            ra = [A['results'][i] for i in ia]
            rb = [B['results'][i] for i in ib]
            ta = build_tables(ra, len(classes), iou_thr, pool)
            tb = build_tables(rb, len(classes), iou_thr, pool)
            n = len(ia)
            gt_total = np.array([t.num_gt.sum() for t in ta])

            ones = np.ones(n)
            full_a = np.array([t.ap(ones, eval_mode) for t in ta])
            full_b = np.array([t.ap(ones, eval_mode) for t in tb])
            common = gt_total >= args.common_min_gt

            d_cls = np.empty((args.iters, len(classes)))
            for k in range(args.iters):
                w = np.bincount(rng.integers(0, n, n), minlength=n)
                w = w.astype(np.float64)
                d_cls[k] = aps(tb, w, eval_mode) - aps(ta, w, eval_mode)
            d_map = np.nanmean(d_cls, axis=1)
            d_common = np.nanmean(d_cls[:, common], axis=1)

            print(f'\n===== {dom}: {n} images, {args.iters} paired '
                  f'replicates =====')
            print(f'full-set mAP  {args.a_name} {100 * full_a.mean():.2f}  '
                  f'{args.b_name} {100 * full_b.mean():.2f}  '
                  f'diff {100 * (full_b.mean() - full_a.mean()):+.2f}')
            lo, hi = ci(d_map)
            print(f'mAP diff      95% CI [{100 * lo:+.2f}, {100 * hi:+.2f}]  '
                  f'P(diff<=0) = {np.mean(d_map <= 0):.3f}')
            lo2, hi2 = ci(d_common)
            names = ','.join(c for c, m in zip(classes, common) if m)
            print(f'common-class mAP diff ({names}): '
                  f'{100 * (full_b[common] - full_a[common]).mean():+.2f}  '
                  f'95% CI [{100 * lo2:+.2f}, {100 * hi2:+.2f}]')
            print(f'{"class":>8} {"#GT":>6} {args.a_name:>9} '
                  f'{args.b_name:>9} {"diff":>7} {"95% CI":>18} '
                  f'{"P(<=0)":>7}')
            for c, name in enumerate(classes):
                lo_c, hi_c = np.nanpercentile(d_cls[:, c], [2.5, 97.5])
                print(f'{name:>8} {int(gt_total[c]):>6} '
                      f'{100 * full_a[c]:>9.2f} {100 * full_b[c]:>9.2f} '
                      f'{100 * (full_b[c] - full_a[c]):>+7.2f} '
                      f'[{100 * lo_c:+6.2f}, {100 * hi_c:+6.2f}] '
                      f'{np.nanmean(d_cls[:, c] <= 0):>7.3f}')
            summary[dom] = dict(full_a=full_a, full_b=full_b, d_cls=d_cls,
                                gt_total=gt_total)

    if args.out:
        np.savez(args.out, classes=np.array(classes),
                 **{f'{d}__{k}': v for d, s in summary.items()
                    for k, v in s.items()})


if __name__ == '__main__':
    main()
