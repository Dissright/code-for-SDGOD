"""Separate cross-view similarity from matching an instance among its scene peers."""
import csv
import numpy as np

from response_report import DEST, ORDER, REF, load, unit, resamples, paired, dump
from relations import within


def identity(x, peers):
    # Queries [object,view,space,dim]. Only clean objects of the same class
    # in the same image compete. Location and box sizes do not enter scoring.
    same = (x * x[:, :1]).sum(-1)
    other = np.full_like(same, -np.inf)
    for col in peers.T:
        ok = col >= 0
        sim = (x[ok] * x[col[ok], :1]).sum(-1)
        other[ok] = np.maximum(other[ok], sim)
    usable = peers[:, 0] >= 0
    gap = same[usable] - other[usable]
    assert np.isfinite(gap).all() and np.all(gap[:, 0] > 0)
    return dict(self_cos=same[usable], peer_cos=other[usable],
                margin=gap, correct_pct=100. * (gap > 0))


def main():
    _, pool, _, rows, _ = load(len(ORDER))
    n = int((rows[:, 0] < REF).sum())
    q = rows[n:]
    peers = within(q)
    ok = peers[:, 0] >= 0
    subset = q[ok]
    print('scene queries, images, classes', len(subset), len(np.unique(subset[:, 0])),
          np.bincount(subset[:, 3]))
    assert (len(q), len(subset)) == (2832, 2468)
    w = resamples(len(ORDER) - REF)
    # A few classes have very few independent scenes. Also report an object
    # average, and its car-only counterpart, with the same image resampling.
    macro = paired(w, subset)
    def pooled(data, take):
        sums = np.zeros((w.shape[1], 4, 4))
        img = subset[take, 0] - REF
        np.add.at(sums, img, data[take])
        weights = w / (w @ np.bincount(img, minlength=w.shape[1]))[:, None]
        return (weights @ sums.reshape(len(sums), -1)).reshape(len(w), 4, 4)

    local = pool[:, :, :, 0].astype(float) - pool[:, :, :, 1]
    scale = np.sqrt((local[:n, 0] ** 2).sum(-1).mean(0))
    local /= scale[None, None, :, :, None]
    mu = local[:n, 0].mean(0)
    centered = local[n:] - mu
    axis = unit(mu)
    orthogonal = centered - (centered * axis).sum(-1, keepdims=True) * axis
    np.testing.assert_allclose((orthogonal * axis).sum(-1), 0, atol=1e-12)
    path = DEST / 'identity.csv'
    with path.with_suffix('.tmp').open('w', newline='') as fp:
        writer = csv.writer(fp)
        writer.writerow(['group','metric','view','comparison','value','lo','hi','valid',
                         'bus','bike','car','motor','person','rider','truck'])
        for name, z in [('center', centered), ('orthogonal', orthogonal)]:
            x = unit(z.transpose(0, 1, 3, 2, 4).reshape(len(q), 4, 4, -1))
            for key, data in identity(x, peers).items():
                dump(writer, name + '_macro', key, *macro(data))
                dump(writer, name + '_objects', key, pooled(data, slice(None)))
                dump(writer, name + '_cars', key, pooled(data, subset[:, 3] == 2))
    path.with_suffix('.tmp').replace(path)


if __name__ == '__main__':
    main()
