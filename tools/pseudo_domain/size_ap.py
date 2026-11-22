"""VOC AP broken down by object size, per domain.

Tests whether small objects lose more under domain shift than large ones.
Size bins follow COCO on the original image (1280x720): small < 32^2,
medium 32^2-96^2, large > 96^2. The detector sees 640x640 inputs on a 40x40
token grid, so a small object covers well under one token there.

Ranges are passed to the evaluator's own ``eval_map``: ground truth outside a
range is ignored and unmatched detections outside it are not counted, which
is the usual COCO-style area evaluation.
"""
import argparse
import pickle

import numpy as np

from mmdet.evaluation.functional import eval_map

COARSE = [(0, 32), (32, 96), (96, 1e5)]
COARSE_NAMES = ['small', 'medium', 'large']
# The benchmark ignores boxes with a side under 32 px, so finer bins start
# there; edges are sqrt(area) on the original image.
FINE = [(32, 48), (48, 64), (64, 96), (96, 128), (128, 192), (192, 1e5)]
FINE_NAMES = ['32-48', '48-64', '64-96', '96-128', '128-192', '>192']


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('dumps', nargs='+',
                   help='pkl files from dump_preds.py; a domain may also be '
                   'taken from a pseudo-val dump with --source-key')
    p.add_argument('--source-key', default='clean',
                   help='condition in a pseudo-val dump used as the source '
                   'reference')
    p.add_argument('--nproc', type=int, default=16)
    p.add_argument('--fine', action='store_true',
                   help='use six size bins from 32 px up instead of COCO')
    p.add_argument('--pseudo-all', action='store_true',
                   help='keep every pseudo-val condition, not only the '
                   'source reference; their corruptions are uniform over '
                   'the image, so they carry no distance effect')
    return p.parse_args()


def main():
    args = parse_args()
    global SCALES, NAMES
    SCALES, NAMES = (FINE, FINE_NAMES) if args.fine else (COARSE,
                                                         COARSE_NAMES)
    by_domain, classes = {}, None
    for path in args.dumps:
        with open(path, 'rb') as f:
            d = pickle.load(f)
        classes = d['classes']
        for key, ann, dets in d['results']:
            if key == args.source_key:
                key = 'source(clean subset)'
            elif 'pseudo_val' in path:
                if not args.pseudo_all:
                    continue
                key = f'pseudo:{key}'
            by_domain.setdefault(key, []).append((ann, dets))

    order = ['source(clean subset)'] + sorted(
        k for k in by_domain if k != 'source(clean subset)')
    table = {}
    for dom in order:
        anns, dets = zip(*[(a, d) for a, d in by_domain[dom]])
        mean_ap, res = eval_map(list(dets), list(anns), scale_ranges=SCALES,
                                iou_thr=0.5, eval_mode='11points',
                                use_legacy_coordinate=True, logger='silent',
                                nproc=args.nproc)
        aps = np.array([r['ap'] for r in res])          # classes x scales
        gts = np.array([r['num_gts'] for r in res])     # classes x scales
        table[dom] = (np.array(mean_ap), aps, gts)

    print('mAP@0.5 by object size, sqrt(area) bins on the original image')
    print(f'{"domain":>22} ' + ' '.join(f'{n:>8}' for n in NAMES)
          + '   #GT per bin')
    for dom in order:
        m, _, gts = table[dom]
        print(f'{dom:>22} ' + ' '.join(f'{100 * v:>8.2f}' for v in m)
              + '   ' + '/'.join(str(t) for t in gts.sum(0)))

    src = table['source(clean subset)'][0]
    print('\nrelative retention vs source (target mAP / source mAP)')
    for dom in order[1:]:
        m = table[dom][0]
        print(f'{dom:>22} ' + ' '.join(
            f'{v / s:>8.2f}' if s > 0 else f'{"-":>8}'
            for v, s in zip(m, src)))

    print('\nper-class AP by size (#GT in brackets)')
    for dom in order:
        _, aps, gts = table[dom]
        print(f'-- {dom}')
        for c, name in enumerate(classes):
            cells = ' '.join(
                f'{100 * aps[c, s]:6.1f}({gts[c, s]:>5})' if gts[c, s] else
                f'{"-":>6}({0:>5})' for s in range(len(SCALES)))
            print(f'{name:>8} {cells}')

    print('\nshare of each size bin per class, all non-source domains pooled')
    pooled = sum(table[d][2] for d in order[1:])
    for c, name in enumerate(classes):
        n = pooled[c].sum()
        print(f'{name:>8} ' + '  '.join(
            f'{b} {pooled[c, s] / max(n, 1):.2f}'
            for s, b in enumerate(NAMES)) + f'  (n={n})')


if __name__ == '__main__':
    main()
