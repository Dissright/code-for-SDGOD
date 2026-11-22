"""Separate two failure modes behind the weak clustering result.

k-means on the source style descriptors recovers the weather and scene
attributes at AMI ~0.07, i.e. barely above chance. That has two very different
explanations:

  A. the descriptor does not encode weather at all, so no unsupervised rule
     could find it and the descriptor has to change, or
  B. the descriptor encodes weather fine, but weather is a low-variance
     direction swamped by scene content, so k-means locks onto content first.

A linear probe separates the two: if weather is linearly decodable with high
accuracy then we are in case B, and the fix is to make the descriptor
content-invariant rather than to abandon source sub-populations. The attribute
labels are used here only as a diagnostic, never as a method input.
"""
import argparse
import os.path as osp

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score
from sklearn.preprocessing import StandardScaler

from analyze import SOURCE, load_attrs, load_feats, unit


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--feat-dir', default='work_dirs/pseudo_domain')
    p.add_argument('--feature', default='style', choices=['style', 'semantic'])
    p.add_argument('--pca-dim', type=int, default=64)
    return p.parse_args()


def main():
    args = parse_args()
    data = load_feats(args.feat_dir, args.feature)
    targets = [d for d in data if d != SOURCE]
    src = data[SOURCE]['feat']
    attrs = load_attrs(data[SOURCE]['paths'])
    weather = np.array([a['weather'] for a in attrs])
    scene = np.array([a['scene'] for a in attrs])

    scaler = StandardScaler().fit(src)
    xs = scaler.transform(src)

    print('\n=== linear decodability of the latent factors (5-fold CV) ===')
    for name, labels in [('weather', weather), ('scene', scene)]:
        keep = np.isin(labels, [v for v, c in zip(*np.unique(labels, return_counts=True)) if c >= 200])
        y = labels[keep]
        acc = cross_val_score(
            LogisticRegression(max_iter=2000, multi_class='multinomial'),
            xs[keep], y, cv=5, scoring='accuracy', n_jobs=5)
        major = max(np.bincount(np.unique(y, return_inverse=True)[1])) / len(y)
        print(f'{name:<9} classes={len(np.unique(y)):<3} '
              f'acc={acc.mean():.3f}+-{acc.std():.3f}  majority={major:.3f}  '
              f'lift={acc.mean() - major:+.3f}')

    print('\n=== how much source variance lies along each factor axis ===')
    total_var = xs.var(0).sum()
    for name, labels, a, b in [
            ('clear->overcast', weather, 'clear', 'overcast'),
            ('city street->highway', scene, 'city street', 'highway')]:
        d = unit(xs[labels == b].mean(0) - xs[labels == a].mean(0))
        proj = xs @ d
        print(f'{name:<22} variance share = {proj.var() / total_var * 100:6.2f}%')

    # Where the clustering actually looks: the leading principal directions.
    xc = xs - xs.mean(0)
    u, s, vt = np.linalg.svd(xc[np.linspace(0, len(xc) - 1, 5000).astype(int)],
                             full_matrices=False)
    print(f'top-1 PC variance share   = {s[0] ** 2 / (s ** 2).sum() * 100:6.2f}%')
    print(f'top-5 PC variance share   = {(s[:5] ** 2).sum() / (s ** 2).sum() * 100:6.2f}%')

    print('\n=== direct distances: source subgroup centroid -> target centroid ===')
    mu, sd = src.mean(0), src.std(0) + 1e-6
    from sklearn.decomposition import PCA
    pca = PCA(n_components=args.pca_dim, random_state=0).fit((src - mu) / sd)
    emb = lambda x: pca.transform((x - mu) / sd)
    z_src = emb(src)
    zt = {t: emb(data[t]['feat']).mean(0) for t in targets}

    print(f'{"subgroup":<26}{"n":>7}' + ''.join(f'{t[:13]:>15}' for t in targets))
    groups = [('ALL', np.ones(len(z_src), bool))]
    for v in ['clear', 'overcast', 'partly cloudy']:
        groups.append((f'weather={v}', weather == v))
    for v in ['city street', 'highway', 'residential']:
        groups.append((f'scene={v}', scene == v))
    for name, m in groups:
        if m.sum() < 50:
            continue
        c = z_src[m].mean(0)
        print(f'{name:<26}{m.sum():>7}' +
              ''.join(f'{np.linalg.norm(zt[t] - c):>15.2f}' for t in targets))


if __name__ == '__main__':
    main()
