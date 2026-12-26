"""On the four propagated paths, compare box coverage, ranking and class decisions."""
import csv
import pickle
from pathlib import Path

import numpy as np

from calibrate import DEST, REF, factors
from detection import iou
from spaces import SPACES
from structure import MODES, ORDER, OUT, VIEWS, WORK


def evaluate(pred, ann):
    # The foreground query is selected without using the category label.
    labels = ann['labels']
    if not len(labels):
        return np.empty((0, 6))
    all_boxes = np.concatenate([ann['bboxes'], ann['bboxes_ignore']])
    overlaps = iou(pred[:, :4], all_boxes)
    bg = overlaps.max(1) < .1
    assert bg.any()
    ov = overlaps[:, :len(labels)]
    owner = ov.argmax(1)
    ok = (ov >= .5) & (owner[:, None] == np.arange(len(labels)))
    scores = pred[:, 4:]
    peak = scores.max(1)
    win = np.where(ok, peak[:, None], -1).argmax(0)
    cols = np.arange(len(labels))
    covered = ok[win, cols]
    top_class = scores[win].argmax(1) == labels
    best_box = np.where(ok, ov, -1).argmax(0)
    geom_class = scores[best_box].argmax(1) == labels
    rank = peak[win] > peak[bg].max()
    # Additionally compare the true-class score against its own hard background.
    rank_cls = np.where(ok, scores[:, labels], -1).max(0) > scores[bg].max(0)[labels]
    return np.column_stack([ov.max(0), covered, covered & rank, covered & top_class,
                            rank_cls, covered & geom_class])


def read(items, end):
    f = factors()
    values, images, classes = [], [], []
    for j in range(REF, end, 16):
        name = f'part_{j:04d}.npz'
        with np.load(OUT/name) as a, np.load(DEST/name) as b:
            np.testing.assert_array_equal(a['idx'], ORDER[j:j+16])
            np.testing.assert_array_equal(b['idx'], a['idx'])
            np.testing.assert_array_equal(b['factors'], f)
            np.testing.assert_array_equal(a['modes'], MODES)
            np.testing.assert_array_equal(b['modes'], SPACES)
            pred = np.concatenate([a['raw'][:, [MODES.index('project')]], b['raw']], 1)
            assert np.isfinite(pred).all()
            for k, idx in enumerate(a['idx']):
                ann = items[idx][1][1]
                classes.extend(ann['labels'])
                images.extend([idx] * len(ann['labels']))
                values.append(np.stack([[evaluate(view, ann) for view in path]
                                        for path in pred[k]], 0).transpose(2, 1, 0, 3))
    return np.array(images), np.array(classes), np.concatenate(values)


def main():
    with (WORK/'size_gift/gift_clean.pkl').open('rb') as fp:
        d = pickle.load(fp)
    items = sorted(zip(d['paths'], d['results']), key=lambda a: Path(a[0]).name)
    im, c, x = read(items, len(ORDER))
    ids = np.sort(ORDER[REF:])
    assert len(im) == 4101 and np.isin(im, ids).all()
    idx = np.searchsorted(ids, im)
    weights = np.ones((1001, len(ids)), dtype='int32')
    weights[1:] = np.random.default_rng(891).multinomial(len(ids), [1/len(ids)] * len(ids), 1000)
    names = ['best_iou_x100', 'coverage', 'beats_bg', 'top_class', 'beats_class_bg', 'best_box_class']
    modes = ['project', *['matched_' + m for m in SPACES], 'matched_random_mean']
    path = DEST/'diagnostics.csv'
    with path.with_suffix('.tmp').open('w', newline='') as fp:
        w = csv.writer(fp)
        w.writerow(['subset','metric','view','comparison','value','lo','hi','valid',*d['classes']])
        for subset, keep in [('all', np.ones(len(im), dtype=bool)),
                             ('common', x[..., 1].all((1, 2)))]:
            print(subset, keep.sum(), np.bincount(c[keep]))
            counts = np.zeros((len(ids), 7))
            sums = np.zeros((len(ids), 7, 3, 4, len(names)))
            np.add.at(counts, (idx[keep], c[keep]), 1)
            np.add.at(sums, (idx[keep], c[keep]), x[keep])
            n = weights @ counts
            valid = (n > 0).all(1)
            y = (weights[valid] @ sums.reshape(len(ids), -1)).reshape(-1, 7, 3, 4, len(names))
            y = 100 * y / n[valid, :, None, None, None]
            y = np.concatenate([y, y[:, :, :, 2:4].mean(3, keepdims=True)], 3)
            for m, metric in enumerate(names):
                if subset == 'common' and m < 2:
                    continue
                for k, base in [(k, None) for k in range(5)] + [(0, 1), (0, 4)]:
                    z = y[:, :, :, k, m]
                    label = modes[k]
                    if base is not None:
                        z = z - y[:, :, :, base, m]
                        label += '-' + modes[base]
                    for name, a in zip((*VIEWS, 'low-clean', 'defocus-clean'),
                                       [*z.transpose(2, 0, 1), z[:, :, 1]-z[:, :, 0], z[:, :, 2]-z[:, :, 0]]):
                        avg = a.mean(1)
                        ci = np.percentile(avg[1:], [2.5, 97.5])
                        w.writerow([subset, metric, name, label, avg[0], *ci, len(avg)-1, *a[0]])
    path.with_suffix('.tmp').replace(path)


if __name__ == '__main__':
    main()
