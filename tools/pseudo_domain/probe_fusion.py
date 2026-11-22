"""Does adding shallow detail help small objects in-domain but hurt under shift?

Small-object detectors routinely fuse shallow, high-resolution features into
the small-object pathway. Using the RoI features saved by probe_size_res.py,
this compares a linear probe on the deepest block alone against the same
probe on the deepest block concatenated with a shallower one, trained on the
source only, per domain and object size.
"""
import argparse

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

BG = 7
SIZE_BINS = [(32, 64), (64, 128), (128, 1e5)]
SIZE_NAMES = ['32-64', '64-128', '>128']
EVALS = ['source_test', 'daytime_foggy', 'dusk_rainy', 'night_rainy',
         'Night-Sunny']
LAYERS = [3, 7, 11, 15, 19, 23]


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--feats', default='work_dirs/probe_size_res.npz')
    p.add_argument('--scale', type=int, default=640)
    p.add_argument('--deep', type=int, default=23)
    p.add_argument('--shallow', type=int, nargs='+', default=[7, 11])
    return p.parse_args()


def fit_eval(d, scale, layers):
    idx = [LAYERS.index(l) for l in layers]
    get = lambda sp: d[f'{sp}__{scale}'][:, idx].reshape(
        len(d[f'{sp}__labels']), -1).astype(np.float32)
    scaler = StandardScaler().fit(get('source_train'))
    clf = LogisticRegression(max_iter=2000, C=0.5, class_weight='balanced',
                             n_jobs=16)
    clf.fit(scaler.transform(get('source_train')), d['source_train__labels'])
    out = {}
    for sp in EVALS:
        y, size = d[f'{sp}__labels'], d[f'{sp}__sizes']
        pred = clf.predict(scaler.transform(get(sp)))
        fg = y != BG
        out[sp] = [(pred[m] == y[m]).mean() if (m := fg & (size >= lo) &
                                                (size < hi)).any() else np.nan
                   for lo, hi in SIZE_BINS]
    return out


def main():
    args = parse_args()
    d = dict(np.load(args.feats))
    base = fit_eval(d, args.scale, [args.deep])
    print(f'object accuracy, linear probe at {args.scale}px; '
          f'bins {SIZE_NAMES}')
    print(f'{"domain":>14} {"L" + str(args.deep) + " alone":>22}')
    for sp in EVALS:
        print(f'{sp:>14} ' + ' '.join(f'{100 * v:6.1f}' for v in base[sp]))
    for sh in args.shallow:
        fused = fit_eval(d, args.scale, [sh, args.deep])
        print(f'\n+ L{sh} concatenated: accuracy and change vs '
              f'L{args.deep} alone')
        for sp in EVALS:
            print(f'{sp:>14} ' + ' '.join(
                f'{100 * f:6.1f}({100 * (f - b):+5.1f})'
                for f, b in zip(fused[sp], base[sp])))


if __name__ == '__main__':
    main()
