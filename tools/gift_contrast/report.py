"""Estimate contrast energy and view sensitivity with held-out, paired image resampling."""
import argparse
import csv

import numpy as np

from axes import ORDER, OUT, PILOT, axis, read


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--end', type=int, default=len(ORDER))
    args = parser.parse_args()
    u = axis()
    data = list(map(read, range(PILOT, args.end)))
    labels = np.concatenate([d['labels'] for d in data])
    images = np.repeat(np.arange(len(data)), [len(d['gt']) for d in data])
    print('held-out images, usable images, boxes, used, classes', len(data), len(set(images)),
          sum(int(d['total']) for d in data), len(labels), np.bincount(labels, minlength=7))
    assert all(np.array_equal(d['views'], data[0]['views']) for d in data)
    names = data[0]['views']
    valid = [d for d in data if len(d['gt'])]
    coords = np.concatenate([d['coords'] for d in valid], axis=3).astype(float)
    x = coords[:, :, 0]-coords[:, :, 1]
    signed = np.einsum('pvnd,pd->pvn', x, u)
    residual = x-signed[..., None]*u[:, None, None]
    # Shapes [32 projections, 4 views, valid instances].
    def stats(z):
        return ((z**2).sum(-1), ((z-z[:, :1])**2).sum(-1))
    terms = {'axis': stats(signed[..., None]), 'rest': stats(residual)}
    for k in ('rot', 'random', 'base', 'diag'):
        m = np.concatenate([d[k] for d in valid], axis=2).astype(float)
        terms[k] = (m[..., 1], m[..., 4])
    for i in range(2):
        np.testing.assert_allclose(terms['axis'][i]+terms['rest'][i], terms['rot'][i], rtol=2e-5, atol=1e-8)
    n = len(data)
    W = np.ones((1001, n))
    W[1:] = np.random.default_rng(9608).multinomial(n, [1/n]*n, size=len(W)-1)
    rows = []
    for label, take in [('all', labels >= 0), ('noncar', labels != 2), ('car', labels == 2)]:
        ids = images[take]
        def aggregate(z):
            # Compress objects per image before bootstrap. Equal weight per projection after normalization.
            buf = np.zeros((n, *z.shape[:2]))
            np.add.at(buf, ids, z[:, :, take].transpose(2, 0, 1))
            return (W @ buf.reshape(n, -1)).reshape(len(W), *z.shape[:2])
        count = W @ np.bincount(ids, minlength=n)
        sums = {k: [aggregate(x) for x in pair] for k, pair in terms.items()}
        rates = {k: err/en[:, :, :1] for k, (en, err) in sums.items()}
        metrics = {'axis_share': sums['axis'][0]/sums['rot'][0],
                   'positive': aggregate(signed > 0)/count[:, None, None],
                   'rest_minus_axis_drift': rates['rest']-rates['axis'],
                   'rotation_minus_base_drift': rates['rot']-rates['base']}
        # Center separately in each view, re-estimating means inside every resample.
        # A large common offset can make drift look small even if differences
        # between objects are poorly preserved.
        centered = {}
        for k, z in [('axis', signed[..., None]), ('rest', residual)]:
            en, err = sums[k]
            mu = np.stack([aggregate(z[..., i]) for i in range(z.shape[-1])], -1)
            mean_energy = (mu**2).sum(-1)/count[:, None, None]
            mean_error = ((mu-mu[:, :, :1])**2).sum(-1)/count[:, None, None]
            metrics[k+'_common_share'] = mean_energy/en
            centered[k] = (err-mean_error)/(en-mean_energy)[:, :, :1]
            metrics[k+'_centered_drift'] = centered[k]
        metrics['rest_minus_axis_centered'] = centered['rest']-centered['axis']
        # With single-image centering, singleton images contribute no energy.
        counts = np.bincount(ids, minlength=n)
        print(label, 'multi-object images, GT', (counts >= 2).sum(), counts[counts >= 2].sum())
        for k, z in [('axis', signed[..., None]), ('rest', residual)]:
            selected = z[:, :, take].transpose(2, 0, 1, 3)
            means = np.zeros((n, *selected.shape[1:]))
            np.add.at(means, ids, selected)
            delta = selected-means[ids]/counts[ids, None, None, None]
            energy = (delta**2).sum(-1)
            error = ((delta-delta[:, :, :1])**2).sum(-1)
            def by_image(v):
                b = np.zeros((n, *v.shape[1:]))
                np.add.at(b, ids, v)
                return (W @ b.reshape(n, -1)).reshape(len(W), *v.shape[1:])
            metrics[k+'_within_image'] = by_image(error)/by_image(energy[:, :, :1])
        metrics['rest_minus_axis_within_image'] = metrics['rest_within_image']-metrics['axis_within_image']
        for name, rate in rates.items():
            metrics[name+'_drift'] = rate
        for key, values in metrics.items():
            for part, group in [('all', slice(None)), ('qkv', slice(0, None, 2)), ('proj', slice(1, None, 2))]:
                for view, a in zip(names, values[:, group].mean(1).T):
                    lo, hi = np.nanpercentile(a[1:], [2.5, 97.5])
                    rows.append([label, key, part, view, a[0], lo, hi])
                    if label == 'all' and part == 'all' and (view != 'clean' or key in ('axis_share', 'positive')):
                        print(key, view, *(round(100*x, 2) for x in (a[0], lo, hi)))
    with (OUT/f'features_{n}.csv').open('w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['group', 'metric', 'part', 'view', 'estimate', 'lo', 'hi'])
        w.writerows(rows)


if __name__ == '__main__':
    main()
