"""Decide whether source sub-populations are a usable candidate set for a
worst-group objective.

The epsilon-ball adversary failed because its candidate set was tiny and
isotropic relative to the shift it stood in for. Replacing it with real source
sub-populations only helps if that set is both large enough and pointed in the
right direction, so this script measures three things:

  Q3  how the source's internal spread compares to the source-to-target gap,
  QD  whether the source's internal axes (clear->overcast, city->highway)
      align with the source-to-target directions,
  QU  whether unsupervised k-means recovers those axes, since the method
      itself may not read the BDD attribute fields.

The attributes are used here only to score the clustering. They are a
diagnostic oracle for this dataset, not an input to any proposed method.
"""
import argparse
import glob
import os.path as osp
import re
from collections import Counter

import numpy as np
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_mutual_info_score, silhouette_score

SOURCE = 'daytime_sunny'
FIELDS = ['weather', 'scene', 'timeofday']
PATTERNS = {f: re.compile(f'<{f}>(.*?)</{f}>') for f in FIELDS}


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--feat-dir', default='work_dirs/pseudo_domain')
    p.add_argument('--feature', default='style', choices=['style', 'semantic'])
    p.add_argument('--pca-dim', type=int, default=64)
    p.add_argument('--k-range', type=int, nargs='+', default=[2, 3, 4, 6, 8])
    p.add_argument('--out', default='work_dirs/pseudo_domain/clusters.npz')
    return p.parse_args()


def load_feats(feat_dir, key):
    data = {}
    for f in sorted(glob.glob(osp.join(feat_dir, '*.npz'))):
        if osp.basename(f).startswith(('_', 'clusters')):
            continue
        z = np.load(f, allow_pickle=True)
        data[str(z['domain'])] = dict(feat=z[key], paths=z['paths'])
        print(f'loaded {str(z["domain"]):<16} {z[key].shape}')
    return data


def load_attrs(paths):
    """Map each JPEGImages path to its annotation attributes."""
    out = []
    for p in paths:
        xml = str(p).replace('/JPEGImages/', '/Annotations/')[:-4] + '.xml'
        rec = {f: '<missing>' for f in FIELDS}
        try:
            with open(xml, 'r', errors='ignore') as fh:
                text = fh.read(2048)
            for f, pat in PATTERNS.items():
                m = pat.search(text)
                if m:
                    rec[f] = m.group(1)
        except OSError:
            pass
        out.append(rec)
    return out


def unit(v):
    n = np.linalg.norm(v)
    return v / n if n > 0 else v


def main():
    args = parse_args()
    data = load_feats(args.feat_dir, args.feature)
    assert SOURCE in data, f'missing {SOURCE}; run extract_feats.py first'
    targets = [d for d in data if d != SOURCE]

    # Whiten and project with source statistics only: the question is how far
    # the targets sit in units of source variation, so the source defines the
    # metric.
    src = data[SOURCE]['feat']
    mu, sd = src.mean(0), src.std(0) + 1e-6
    pca = PCA(n_components=args.pca_dim, random_state=0).fit((src - mu) / sd)
    print(f'\nPCA({args.pca_dim}) keeps '
          f'{100 * pca.explained_variance_ratio_.sum():.1f}% of source variance')

    def embed(x):
        return pca.transform((x - mu) / sd)

    zs = {d: embed(v['feat']) for d, v in data.items()}
    z_src, c_src = zs[SOURCE], zs[SOURCE].mean(0)
    spread = np.sqrt(((z_src - c_src) ** 2).sum(1).mean())

    print(f'\n=== Q3: source spread vs source-to-target gap '
          f'(feature={args.feature}) ===')
    print(f'source RMS spread = {spread:.3f}')
    print(f'{"target":<16}{"centroid gap":>14}{"gap/spread":>12}{"tgt spread":>12}')
    tdir = {}
    for t in targets:
        c_t = zs[t].mean(0)
        gap = np.linalg.norm(c_t - c_src)
        tdir[t] = unit(c_t - c_src)
        t_spread = np.sqrt(((zs[t] - c_t) ** 2).sum(1).mean())
        print(f'{t:<16}{gap:>14.3f}{gap / spread:>12.2f}{t_spread:>12.3f}')

    attrs = load_attrs(data[SOURCE]['paths'])
    weather = np.array([a['weather'] for a in attrs])
    scene = np.array([a['scene'] for a in attrs])

    print(f'\n=== QD: do source-internal axes point at the targets? ===')
    print('cosine between a within-source direction and each source->target '
          'direction\n')
    axes = {}
    for name, labels, a, b in [
            ('clear->overcast', weather, 'clear', 'overcast'),
            ('clear->partly cloudy', weather, 'clear', 'partly cloudy'),
            ('city street->highway', scene, 'city street', 'highway'),
            ('city street->residential', scene, 'city street', 'residential'),
    ]:
        ma, mb = labels == a, labels == b
        if ma.sum() < 50 or mb.sum() < 50:
            continue
        axes[name] = z_src[mb].mean(0) - z_src[ma].mean(0)

    hdr = f'{"source-internal axis":<26}{"length":>9}{"len/gap":>9}'
    hdr += ''.join(f'{t[:13]:>15}' for t in targets)
    print(hdr)
    for name, vec in axes.items():
        mean_gap = np.mean([np.linalg.norm(zs[t].mean(0) - c_src) for t in targets])
        row = f'{name:<26}{np.linalg.norm(vec):>9.3f}{np.linalg.norm(vec) / mean_gap:>9.2f}'
        for t in targets:
            row += f'{float(np.dot(unit(vec), tdir[t])):>15.3f}'
        print(row)

    print('\nfor reference, cosine between the source->target directions:')
    print(f'{"":<26}' + ''.join(f'{t[:13]:>15}' for t in targets))
    for t1 in targets:
        print(f'{t1:<26}' + ''.join(
            f'{float(np.dot(tdir[t1], tdir[t2])):>15.3f}' for t2 in targets))

    print('\n=== QU: does unsupervised k-means recover the attribute axes? ===')
    sub_idx = np.linspace(0, len(z_src) - 1, min(len(z_src), 5000)).astype(int)
    combo = np.array([f'{w}|{s}' for w, s in zip(weather, scene)])
    print(f'{"k":<4}{"silhouette":>12}{"AMI weather":>13}{"AMI scene":>11}'
          f'{"AMI combo":>11}  sizes')
    best = None
    for k in args.k_range:
        km = KMeans(n_clusters=k, n_init=10, random_state=0).fit(z_src)
        sil = silhouette_score(z_src[sub_idx], km.labels_[sub_idx])
        row = (f'{k:<4}{sil:>12.4f}'
               f'{adjusted_mutual_info_score(weather, km.labels_):>13.4f}'
               f'{adjusted_mutual_info_score(scene, km.labels_):>11.4f}'
               f'{adjusted_mutual_info_score(combo, km.labels_):>11.4f}  '
               f'{np.bincount(km.labels_, minlength=k).tolist()}')
        print(row)
        if best is None or sil > best[1]:
            best = (k, sil, km)

    k, sil, km = best
    print(f'\n=== per-cluster composition and distance to targets (k={k}) ===')
    hdr = f'{"cluster":<9}{"n":>7}  {"dominant weather / scene":<34}'
    hdr += ''.join(f'{t[:13]:>15}' for t in targets)
    print(hdr)
    for c in range(k):
        m = km.labels_ == c
        w = Counter(weather[m]).most_common(1)[0]
        s = Counter(scene[m]).most_common(1)[0]
        desc = f'{w[0]} {100 * w[1] / m.sum():.0f}% / {s[0]} {100 * s[1] / m.sum():.0f}%'
        row = f'{c:<9}{m.sum():>7}  {desc:<34}'
        for t in targets:
            row += f'{np.linalg.norm(zs[t].mean(0) - z_src[m].mean(0)):>15.3f}'
        print(row)
    row = f'{"ALL":<9}{len(z_src):>7}  {"":<34}'
    for t in targets:
        row += f'{np.linalg.norm(zs[t].mean(0) - c_src):>15.3f}'
    print(row)

    np.savez_compressed(
        args.out, labels=km.labels_, paths=data[SOURCE]['paths'],
        centers=km.cluster_centers_, k=k, spread=spread, feature=args.feature,
        weather=weather, scene=scene)
    print(f'\nsaved to {osp.abspath(args.out)}')


if __name__ == '__main__':
    main()
