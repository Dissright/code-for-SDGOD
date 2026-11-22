"""Score models on the source-only pseudo-target domains.

Every condition is a corrupted copy of the same source images, so the
bootstrap draws one set of image multiplicities and applies it to all
conditions and all models at once. The group means and their pairwise
differences then carry the correct correlation.
"""
import argparse
import os.path as osp
from itertools import combinations
from multiprocessing import Pool

import numpy as np

from bootstrap_ap import aps, build_tables, load
from make_pseudo_val import FAR, NEAR


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('dumps', nargs='+', help='name=path.pkl')
    p.add_argument('--iters', type=int, default=1000)
    p.add_argument('--seed', type=int, default=0)
    return p.parse_args()


def main():
    args = parse_args()
    models = dict(x.split('=', 1) for x in args.dumps)
    conds = ['clean', *NEAR, *FAR]
    groups = dict(near=list(NEAR), far=list(FAR))

    ids, tables = None, {}
    with Pool(16) as pool:
        for name, path in models.items():
            d = load([path])
            for c in conds:
                idx = [i for i, r in enumerate(d['results']) if r[0] == c]
                order = sorted(idx, key=lambda i: osp.basename(d['paths'][i]))
                cid = [osp.basename(d['paths'][i]) for i in order]
                if ids is None:
                    ids = cid
                assert cid == ids, f'{name}/{c} covers different images'
                tables[name, c] = build_tables(
                    [d['results'][i] for i in order], len(d['classes']),
                    d['iou_thr'], pool)
            eval_mode = d['eval_mode']

    n = len(ids)
    names = list(models)

    def score(w):
        m = {(k, c): np.nanmean(aps(tables[k, c], w, eval_mode))
             for k in names for c in conds}
        for k in names:
            for g, cs in groups.items():
                m[k, g] = np.mean([m[k, c] for c in cs])
        return m

    full = score(np.ones(n))
    rng = np.random.default_rng(args.seed)
    boots = [score(np.bincount(rng.integers(0, n, n), minlength=n)
                   .astype(np.float64)) for _ in range(args.iters)]

    print(f'{n} source images per condition, {args.iters} joint replicates')
    print(f'{"condition":>13} ' + ' '.join(f'{k:>9}' for k in names))
    for c in conds + list(groups):
        if c == 'fog_heavy':
            print('  -- near (bank-candidate relatives) --')
        if c == 'defocus':
            print('  -- far (no counterpart in the bank) --')
        if c == 'near':
            print('  -- group means --')
        print(f'{c:>13} ' + ' '.join(f'{100 * full[k, c]:>9.2f}'
                                      for k in names))

    print('\npairwise differences, 95% CI over images')
    for a, b in combinations(names, 2):
        for c in ['clean', 'near', 'far']:
            d = np.array([m[b, c] - m[a, c] for m in boots])
            lo, hi = np.percentile(d, [2.5, 97.5])
            print(f'{b:>9} - {a:<9} {c:>5}: '
                  f'{100 * (full[b, c] - full[a, c]):+.2f} '
                  f'[{100 * lo:+.2f}, {100 * hi:+.2f}]  '
                  f'P(<=0)={np.mean(d <= 0):.3f}')


if __name__ == '__main__':
    main()
