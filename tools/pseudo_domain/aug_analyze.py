"""Score augmentation-derived directions against the measured domain shifts.

Each direction is the paired mean of (augmented - clean) over the same source
images, so preprocessing bias cancels. The identity row is the control: a
near-zero cosine everywhere means the pipeline introduces no spurious
direction of its own.

The final table reports, for every target, the best single direction from each
source of candidates, and what a small combined bank spans. What matters is
not any one number but whether the union of language and augmentation covers
all four targets, since language alone was measured to miss the two synthetic
ones.
"""
import argparse
import os.path as osp

import numpy as np

from text_direction import SOURCE, TGT_PROMPTS, unit


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--feat-dir', default='work_dirs/pseudo_domain')
    p.add_argument('--aug', default='work_dirs/pseudo_domain/aug_feats.npz')
    return p.parse_args()


def main():
    args = parse_args()
    targets = list(TGT_PROMPTS)

    src = np.load(osp.join(args.feat_dir, f'{SOURCE}.npz'), allow_pickle=True)
    s_feat = src['style'].astype(np.float64)
    mu, sd = s_feat.mean(0), s_feat.std(0) + 1e-6
    c_src = ((s_feat - mu) / sd).mean(0)

    true = {}
    for d in targets:
        t = np.load(osp.join(args.feat_dir, f'{d}.npz'),
                    allow_pickle=True)['style'].astype(np.float64)
        true[d] = unit(((t - mu) / sd).mean(0) - c_src)

    z = np.load(args.aug, allow_pickle=True)
    names = [k for k in z.files if k != 'paths']
    clean = (z['identity'].astype(np.float64) - mu) / sd

    dirs = {}
    for n in names:
        if n == 'identity':
            continue
        aug = (z[n].astype(np.float64) - mu) / sd
        dirs[n] = (aug - clean).mean(0)

    # Control: the identity transform against the stored features for the same
    # images. Any large value here would mean the two pipelines disagree.
    stored = ((s_feat - mu) / sd)
    paths = [str(p) for p in z['paths']]
    all_paths = [str(p) for p in src['paths']]
    pos = {p: i for i, p in enumerate(all_paths)}
    sel = [pos[p] for p in paths]
    ident_dir = (clean - stored[sel]).mean(0)
    print('=== control: identity transform vs the stored features ===')
    print(f'{"target":<16}{"cosine":>10}')
    for d in targets:
        print(f'{d:<16}{float(np.dot(unit(ident_dir), true[d])):>10.3f}')
    print(f'(identity shift length = {np.linalg.norm(ident_dir):.3f}, '
          f'typical target shift length = '
          f'{np.mean([np.linalg.norm(((np.load(osp.join(args.feat_dir, d + ".npz"), allow_pickle=True)["style"].astype(np.float64) - mu) / sd).mean(0) - c_src) for d in targets]):.3f})')

    print('\n=== cosine between each augmentation direction and each target ===')
    print(f'{"augmentation":<16}' + ''.join(f'{d[:13]:>15}' for d in targets))
    for n, v in dirs.items():
        u = unit(v)
        print(f'{n:<16}' + ''.join(f'{float(np.dot(u, true[d])):>15.3f}'
                                   for d in targets))

    print('\n=== best augmentation per target ===')
    print(f'{"target":<16}{"best augmentation":<18}{"cosine":>9}')
    for d in targets:
        best = max(dirs, key=lambda n: np.dot(unit(dirs[n]), true[d]))
        print(f'{d:<16}{best:<18}{float(np.dot(unit(dirs[best]), true[d])):>9.3f}')

    print('\n=== how much does the whole augmentation bank span? ===')
    print('cosine of the true shift with its projection onto the span of all '
          'augmentation directions\n')
    B = np.stack([unit(v) for v in dirs.values()])
    Q, _ = np.linalg.qr(B.T)
    print(f'{"target":<16}{"span cosine":>13}{"bank size":>11}')
    for d in targets:
        proj = Q @ (Q.T @ true[d])
        print(f'{d:<16}{float(np.linalg.norm(proj)):>13.3f}{len(dirs):>11}')


if __name__ == '__main__':
    main()
