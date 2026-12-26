"""Source-only feasibility of supervising comparisons across two independent scenes."""
import csv
import pickle
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'spatial_transfer'))
from rank import assign, WORK


def panel_ap(pos, neg, pos_id, neg_id, weights):
    # Uninterpolated AP. A shared set of detected GTs and one FP per eligible
    # scene/class, including those from the positive's own scene. Group ties.
    s = np.r_[pos, neg]
    order = np.argsort(-s, kind='stable')
    ids = np.r_[pos_id, neg_id][order]
    positive = order < len(pos)
    ends = np.r_[np.flatnonzero(np.diff(s[order])), len(s)-1]
    values = []
    for start in range(0, len(weights), 32):
        mass = weights[start:start+32, ids]
        total = mass.cumsum(1)[:, ends]
        hits = (mass * positive).cumsum(1)[:, ends]
        precision = hits / np.maximum(total, 1)
        recall = hits / np.maximum(1, hits[:, -1:])
        assert (hits[:, -1] > 0).all()
        def area(x):
            return (np.diff(x, axis=1, prepend=0)*precision).sum(1)
        values.extend(np.stack([area(recall), 2*area(np.minimum(recall, .5)),
                                2*area(np.maximum(recall-.5, 0))], axis=1))
    return 100 * np.asarray(values)


def compare(tp, fp, owner, label, view):
    n = len(fp)
    lost = np.zeros((n, n), dtype=np.int32)
    gained = np.zeros_like(lost)
    counts = np.zeros_like(lost)
    stable = (tp[:, 0] > 0) & (tp[:, view] > 0)
    weights = np.random.default_rng(891).multinomial(n, np.full(n, 1/n), size=400).astype(float)
    panel_weights = np.vstack([np.ones(n), weights])
    panel, by_class = [], []
    for c in range(7):
        pos = stable & (label == c)
        rows = owner[pos]
        ref = fp[:, :, c]
        ok = (ref[:, 0] > 0) & (ref[:, view] > 0)
        panel.append([panel_ap(tp[pos, v], ref[ok, v], rows, np.flatnonzero(ok), panel_weights)
                      for v in (0, view)])
        clean = tp[pos, 0, None] - ref[None, :, 0]
        aug = tp[pos, view, None] - ref[None, :, view]
        # Same panel as AP, including within-image pairs and half-credit for ties.
        def win(m):
            m = m[:, ok]
            return 100 * ((m > 0).mean() + .5 * (m == 0).mean())
        by_class.append(dict(n_pos=int(pos.sum()), n_neg=int(ok.sum()),
                             win_clean=win(clean), win_aug=win(aug),
                             ap_clean=panel[-1][0][0, 0], ap_aug=panel[-1][1][0, 0]))
        valid = ok[None, :] & (rows[:, None] != np.arange(n)) & (clean != 0) & (aug != 0)
        np.add.at(counts, rows, valid)
        np.add.at(lost, rows, valid & (clean > 0) & (aug < 0))
        np.add.at(gained, rows, valid & (clean < 0) & (aug > 0))
    assert not counts.diagonal().any() and (lost + gained <= counts).all()
    # Both roles are played by the same set of images. Resample scenes jointly.
    a, b = np.mean(panel, axis=0)
    before, after = a[:, 0], b[:, 0]
    np.testing.assert_allclose((b-a)[:, 1:].mean(1), after-before, atol=1e-9)
    slices = {}
    for k, side in [(1, 'first'), (2, 'second')]:
        diff = b[:, k]-a[:, k]
        slices[side], slices[side+'_lo'], slices[side+'_hi'] = diff[0], *np.percentile(diff[1:], [2.5, 97.5])
    ap_lo, ap_hi = np.percentile((after - before)[1:], [2.5, 97.5])
    def total(m):
        return np.sum((weights @ m) * weights, axis=1)
    lo, hi = np.percentile(100 * total(lost - gained) / total(counts), [2.5, 97.5])
    scale = 100 / counts.sum()
    return dict(stable_gt=int(stable.sum()), pairs=int(counts.sum()),
                lost_pct=lost.sum()*scale, gained_pct=gained.sum()*scale,
                net_pct=(lost.sum()-gained.sum())*scale, lo=lo, hi=hi,
                batch2_active_pct=100*np.count_nonzero(lost + lost.T)/(n*(n-1)),
                mean_pairs_batch2=2*lost.sum()/(n*(n-1)),
                panel_clean=before[0], panel_aug=after[0], panel_delta=after[0]-before[0],
                panel_lo=ap_lo, panel_hi=ap_hi,
                macro_win_delta=np.mean([r['win_aug']-r['win_clean'] for r in by_class]),
                **slices), by_class


def main():
    torch.set_num_threads(1)
    with (WORK / 'size_gift/gift_clean.pkl').open('rb') as f:
        d = pickle.load(f)
    items = sorted(zip(d['paths'], d['results']), key=lambda x: Path(x[0]).name)
    assert len(items) == 996 and all(Path(p).parents[2].name == 'clean' for p, _ in items)
    anns = [r[1] for _, r in items]
    owner = np.repeat(np.arange(len(anns)), [len(a['labels']) for a in anns])
    label = np.concatenate([a['labels'] for a in anns])
    rows, classes = [], []
    for model in ('gift', 'base'):
        raw = np.load(WORK / f'paired_ranking/{model}.npy', mmap_mode='r')
        assert raw.shape == (len(items), 3, 900, 11)
        pos, neg = [], []
        for j in range(3):
            p, q = zip(*(assign(raw[i, j], a)[:2] for i, a in enumerate(anns)))
            pos.append(np.concatenate(p))
            neg.append(np.stack(q))
        for v, name in [(2, 'defocus'), (1, 'low_contrast')]:
            result, by_class = compare(np.stack(pos, 1), np.stack(neg, 1), owner, label, v)
            classes.extend(dict(model=model, view=name, label=c, **r)
                           for c, r in zip(d['classes'], by_class))
            rows.append(dict(model=model, view=name, **result))
            print(model, name, result, flush=True)
    path = WORK / 'shared_errors/flips.csv'
    path.parent.mkdir(exist_ok=True)
    for file, data in [(path, rows), (path.with_name('flip_classes.csv'), classes)]:
        with file.open('w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=list(data[0]))
            w.writeheader()
            w.writerows(data)


if __name__ == '__main__':
    main()
