"""Audit propagated energy and paired continuous AP for the same 612 images."""
import csv
import pickle
from pathlib import Path

import numpy as np

from calibrate import DEST, REF, factors
from integral import check, measure
from spaces import SPACES
from structure import WORK, OUT, ORDER, MODES, VIEWS


def energy_report():
    with np.load(DEST/'energy.npz') as data:
        np.testing.assert_array_equal(data['ids'], ORDER[REF:])
        np.testing.assert_array_equal(data['factors'], factors())
        e = data['energy'][::16].astype(float)
    assert e.shape == (39, 3, 4, 32) and np.isfinite(e).all()
    with (DEST/'energy.csv').open('w', newline='') as fp:
        w = csv.writer(fp)
        w.writerow(['view','group','space','rms','ratio','min_module','median_module','max_module'])
        for v, view in enumerate(VIEWS):
            for name, sl in [('all',slice(None)),('qkv',slice(0,None,2)),('proj',slice(1,None,2))]:
                a = e[:, v, :, sl].mean(0)
                rms = np.sqrt(a.sum(1))
                ratios = np.sqrt(a / a[:1])
                for k, key in enumerate(('project', *SPACES)):
                    w.writerow([view, name, key, rms[k], rms[k]/rms[0], *np.quantile(ratios[k], [0,.5,1])])


def main():
    check()
    energy_report()
    with (WORK/'size_gift/gift_clean.pkl').open('rb') as fp:
        dump = pickle.load(fp)
    items = sorted(zip(dump['paths'], dump['results']), key=lambda t: Path(t[0]).name)
    ids = ORDER[REF:]
    raw, errs = [], []
    for j in range(REF, len(ORDER), 16):
        name = f'part_{j:04d}.npz'
        with np.load(OUT/name) as a, np.load(DEST/name) as b:
            np.testing.assert_array_equal(a['idx'], ORDER[j:j+16])
            np.testing.assert_array_equal(b['idx'], a['idx'])
            raw.append(np.concatenate([a['raw'][:, [MODES.index('project')]], b['raw']], 1))
            errs.extend(b['errors'])
    errs = np.stack(errs)
    assert errs.shape == (117, 11) and errs[:, :4].max() < .002 and errs[:, 4:].max() < 1e-5
    pred = np.concatenate(raw)[np.argsort(ids)]
    assert np.isfinite(pred).all()
    anns = [items[i][1][1] for i in np.sort(ids)]
    n = len(ids)
    w = np.ones((1001, n), 'int32')
    w[1:] = np.random.default_rng(891).multinomial(n, [1/n]*n, 1000)
    counts = np.stack([np.bincount(a['labels'], minlength=7) for a in anns])
    w = w[(w @ counts > 0).all(1)]
    scores = {}
    for i, key in enumerate(('project', *SPACES)):
        scores[key] = np.stack([measure(pred[:, i, v], anns, w) for v in range(3)])
    scores['random_mean'] = (scores[SPACES[1]] + scores[SPACES[2]])/2
    with (DEST/'ap.csv').open() as fp:
        ref = {(r['comparison'], r['view']): float(r['integral']) for r in csv.DictReader(fp)}
    with (DEST/'integral.csv').open('w', newline='') as fp:
        writer = csv.writer(fp)
        writer.writerow(['comparison','view','delta','lo','hi','drop_min','drop_max',*dump['classes']])
        for name in (*SPACES,'random_mean'):
            key = 'project-matched_' + name
            a = scores['project'] - scores[name]
            for view, z in zip((*VIEWS,'low-clean','defocus-clean'), [*a,a[1]-a[0],a[2]-a[0]]):
                m = z.mean(0)
                np.testing.assert_allclose(m[0], ref[key,view], atol=1e-6)
                loo = (z[:, 0].sum() - z[:, 0])/6
                writer.writerow([key,view,m[0],*np.percentile(m[1:], [2.5,97.5]),loo.min(),loo.max(),*z[:, 0]])
    print('Validated 117 reference predictions and continuous AP contrasts')


if __name__ == '__main__':
    main()
