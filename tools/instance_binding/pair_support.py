"""Count annotation support for displacement-matched same-class patch pairs.

Uses only image paths and VOC annotations from the existing clean validation cache.
Does not use model outputs. A patch center is a box proxy, not a mask label.
"""
from collections import Counter, defaultdict
import csv
from pathlib import Path
import pickle

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
CACHE = ROOT / 'work_dirs/size_gift/gift_clean.pkl'
OUT = ROOT / 'work_dirs/instance_binding'
GRID = np.indices((40, 40))[::-1].reshape(2, -1).T + .5


def groups(ann, width, height, fraction):
    """Yield (class, dx, dy), same and distinct token pairs, in row-major order."""
    boxes = np.vstack((ann['bboxes'], ann['bboxes_ignore']))
    boxes = (boxes + [0, 0, 1, 1]) * np.tile([40/width, 40/height], 2)
    labels = ann['labels']
    center = (boxes[:, :2]+boxes[:, 2:])/2
    offset = GRID[:, None] - center
    half = (boxes[:, 2:]-boxes[:, :2])/2
    def inside(scale):
        return ((offset >= -scale*half) & (offset < scale*half)).all(-1)
    # Ambiguity is checked on the original boxes, even when taking a smaller core.
    unique = inside(1).sum(1) == 1
    patch, owner = np.where(inside(fraction)[:, :len(labels)] & unique[:, None])
    for c in np.unique(labels[owner]):
        ids = np.flatnonzero(labels[owner] == c)
        if len(np.unique(owner[ids])) < 2:
            continue
        u, v = np.triu_indices(len(ids), k=1)
        i, j = ids[u], ids[v]
        xy = (GRID[patch[j]] - GRID[patch[i]]).astype(int)
        pools = defaultdict(lambda: ([], []))
        for a, b, delta in zip(i, j, xy):
            pools[tuple(delta)][int(owner[a] != owner[b])].append((int(patch[a]), int(patch[b])))
        for (dx, dy), (same, other) in pools.items():
            if same and other:
                yield (int(c), int(dx), int(dy)), same, other


def main():
    with CACHE.open('rb') as f:
        data = pickle.load(f)
    paths = [Path(p) for p in data['paths']]
    assert len(paths) == len(data['results']) == 996 and len(set(paths)) == 996
    assert all(p.parents[2].name == 'clean' for p in paths)
    counter = Counter()
    for path, result in zip(paths, data['results']):
        with Image.open(path) as im:
            w, h = im.size
        for fraction in (1., .6):
            seen = set()
            for (cls, dx, dy), same, diff in groups(result[1], w, h, fraction):
                for label in ('all', data['classes'][cls]):
                    seen.add(label)
                    counter[fraction, label, 'offsets'] += 1
                    counter[fraction, label, 'comparisons'] += min(len(same), len(diff))
            for label in seen:
                counter[fraction, label, 'images'] += 1
    OUT.mkdir(exist_ok=True, parents=True)
    with (OUT / 'coverage.csv').open('w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['fraction','label','images','offsets','comparisons'])
        for fraction in (1., .6):
            for label in ('all', *data['classes']):
                writer.writerow([fraction,label] + [counter[fraction,label,k] for k in ('images','offsets','comparisons')])


if __name__ == '__main__':
    main()
