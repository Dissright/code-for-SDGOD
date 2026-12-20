"""Paired source-only report for the fixed clean-correction cohort."""
import csv
import pickle
import sys
from pathlib import Path

import numpy as np

work = Path(__file__).resolve().parents[2]/'work_dirs'
root = work/'gift_delta'
out = root/'audit_cpu'
sys.path.insert(0, str(work/'paired_ranking'))
from measure import iou

with (work/'size_gift/gift_clean.pkl').open('rb') as f:
    dump = pickle.load(f)
items = sorted(zip(dump['paths'], dump['results']), key=lambda row: Path(row[0]).name)
cases = np.loadtxt(root/'defocus_cases.csv', delimiter=',', skiprows=1, dtype=int)
first = np.sort(np.random.default_rng(20261129).choice(len(items), 256, replace=False))
ids = np.unique(cases[:, 0])
assert len(cases) == 97 and len(ids) == 85
pilot = '--partial' in sys.argv
if pilot:
    ids = np.array([i for i in ids if (out/f'part_{i:04d}.npz').exists()])
    cases = cases[np.isin(cases[:, 0], ids)]
    outdir = out/'partial'
    outdir.mkdir(exist_ok=True)
else:
    outdir = out

names = ['Delta', 'Delta_off', 'D_back_G_head', 'G_back_D_head', 'GIFT', 'GIFT_off']
views = ['clean', 'low_contrast', 'defocus']
cohort = {(i, g): s for i, g, _, s, *_ in cases}
weights = np.random.default_rng(893).multinomial(len(ids), np.full(len(ids), 1/len(ids)), size=5000)


def paired(diff, images):
    pos = np.searchsorted(ids, images)
    count = np.bincount(pos, minlength=len(ids))
    sums = np.bincount(pos, weights=diff, minlength=len(ids))
    den = weights @ count
    samples = (weights @ sums)[den > 0]/den[den > 0]
    return [diff.mean(), *np.percentile(samples, [2.5, 97.5])]


def write(name, headers, rows):
    with (outdir/(name+'.csv')).open('w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(headers.split())
        writer.writerows(rows)


def score(x, ann):
    # Highest class score at IoU>=0.5 and closest same-class ownership.
    ov = iou(x[:, :4], ann['bboxes'])
    labs = ann['labels']
    result = []
    for g, c in enumerate(labs):
        same = np.flatnonzero(labs == c)
        ok = (same[ov[:, same].argmax(1)] == g) & (ov[:, g] >= .5)
        scores = x[ok, 4:]
        if not len(scores):
            result.append([-1, np.nan, 0])
            continue
        row = scores[scores.max(1).argmax()]
        result.append([row.argmax(), row[c]-np.delete(row, c).max(), scores[:, c].max()])
    return np.array(result)


features, predictions, keys = [], [], []
for i in ids:
    with np.load(out/f'part_{i:04d}.npz') as p:
        assert p['idx'].item() == i
        features.append(p['metrics'][0])
        raw = p['raw'][0]
    ann = items[i][1][1]
    keys.extend((i, g, c, cohort.get((i, g), -1)) for g, c in enumerate(ann['labels']))
    predictions.append(np.array([[score(x, ann) for x in view] for view in raw]))
features = np.array(features)
# Reconstruct spatial vs. image-wide components relative to frozen feature energy.
# On a regular grid the per-channel spatial mean and the centered map are orthogonal.
power = features[..., 0]**2
spatial = power*features[..., 2]
drift = features[..., 1]*(power+1e-4)
spatial_drift = spatial*features[..., 3]
assert (drift >= spatial_drift-1e-6).all()
features = np.concatenate([features, np.stack([spatial, power-spatial,
                           spatial_drift, drift-spatial_drift], axis=-1)], axis=-1)
predictions = np.concatenate(predictions, axis=2)
im, gt, labels, flag = np.array(keys).T
hit = predictions[..., 0] == labels
fixed = flag >= 0
old = flag == 1
np.testing.assert_array_equal(np.array(keys)[fixed], cases[:, :4])
original = np.load(work/'gift_transfer/gift_cls.npy')
off = np.load(work/'gift_transfer/off_cls.npy')
key = np.load(work/'gift_transfer/gift.npz')['rec'][0, :, :3].astype(int)
sel = np.isin(key[:, 0], ids)
np.testing.assert_array_equal(key[sel], np.array(keys)[:, :3])
print('images, gt, fixed, legacy', len(ids), len(im), fixed.sum(), old.sum())
for name, ref, idx in [('gift', original, 4), ('off', off, 5)]:
    cpu_labels = predictions[:, idx, :, 0].T
    gpu_labels = np.nan_to_num(ref[sel, :, 0], nan=-1)
    print(name, 'cpu/gpu class mismatch all, fixed', (cpu_labels != gpu_labels).sum(),
          (cpu_labels[fixed] != gpu_labels[fixed]).sum())

rows = []
for j, name in enumerate(('relative_rms', 'objective', 'spatial_fraction', 'centered_error',
                          'in_boxes', 'outside_boxes', 'spatial_power', 'mean_power',
                          'spatial_drift', 'mean_drift')):
    for v, view in enumerate(('low_contrast', 'defocus', 'train_appearance')):
        for level, x in zip(('11', '15', '23', 'avg'), [features[:, v, :, k, j] for k in range(3)]+[features[:, v, :, :, j].mean(2)]):
            a, b = x.T
            rows.append([name, view, level, a.mean(), b.mean(), *paired(b-a, ids)])
            if level == 'avg' and (j in (1, 3, 4, 5) or v == 0):
                print(name, view, np.round(rows[-1][3:], 4))
write('features', 'metric view level gift delta diff low high', rows)

both = fixed & hit[0, 0] & hit[0, 4]
both_corr = both & (predictions[0, [1, 5], :, 0] >= 0).all(0) & ~hit[0, 1] & ~hit[0, 5]
eligible = (predictions[0, :, :, 0] >= 0).all(0)
g_corr = eligible & hit[0, 4] & ~hit[0, 5]
d_corr = eligible & hit[0, 0] & ~hit[0, 1]
cohorts = [('fixed97', fixed), ('legacy92', old), ('both_clean_correct', both),
           ('both_corrected', both_corr), ('other_objects_same_images', ~fixed),
           ('cpu_gift_corrected', g_corr), ('cpu_delta_corrected', d_corr),
           ('either_corrected', g_corr | d_corr), ('all_objects', np.ones_like(fixed)),
           ('initial_split', fixed & np.isin(im, first)), ('remaining_split', fixed & ~np.isin(im, first))]
rows = []
for group, mask in cohorts:
    if not mask.any():
        continue
    for k, name in enumerate(names):
        values = hit[:, k][:, mask].sum(1)
        rows.append([group, name, mask.sum(), *values, *np.sum(predictions[:, k, mask, 0] < 0, 1)])
        if group in ('fixed97', 'both_clean_correct', 'both_corrected', 'other_objects_same_images'):
            print(group, name, mask.sum(), values)
write('cohorts', 'group variant n clean low_contrast defocus missing_clean missing_low missing_defocus', rows)
rows = []
for group, mask in cohorts:
    if not mask.any():
        continue
    for v, view in enumerate(views):
        for a, b in [(0, 4), (2, 4), (0, 3), (0, 1), (4, 5), (1, 5)]:
            x, y = hit[v, a, mask], hit[v, b, mask]
            rows.append([group, view, names[a], names[b], mask.sum(), (x & ~y).sum(), (y & ~x).sum(),
                         *paired(100*(x.astype(int)-y), im[mask])])
write('changes', 'group view variant ref n gained lost delta_pp lo_pp hi_pp', rows)
np.savez(outdir/'objects.npz', keys=keys, predictions=predictions, names=names, views=views)

# Difference in the on-off gains. When comparing representations in a
# fixed downstream detector the shared off prediction cancels exactly.
rows = []
for group, mask in cohorts:
    for v, view in enumerate(views):
        for name, values in [('correct_pp', hit.astype(float)*100),
                             ('margin', predictions[..., 1]), ('true_score', predictions[..., 2])]:
            use = mask & np.isfinite(values[v]).all(0)
            if not use.any():
                continue
            delta, doff, db_gh, gb_dh, gift, goff = values[v][:, use]
            for test, x, y in [('on_off', delta-doff, gift-goff),
                               ('backbone_G_head', db_gh, gift),
                               ('backbone_D_head', delta, gb_dh),
                               ('downstream_G_backbone', gb_dh, gift),
                               ('downstream_D_backbone', delta, db_gh),
                               ('off', doff, goff), ('full', delta, gift)]:
                rows.append([group, view, name, test, use.sum(), x.mean(), y.mean(),
                             *paired(x-y, im[use])])
write('mechanism', 'group view metric test n delta gift diff lo hi', rows)
