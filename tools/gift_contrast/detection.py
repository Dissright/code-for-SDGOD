"""Paired source-only detector comparisons from raw GIFT and intervention caches."""
import argparse
import csv
import pickle
import sys
from pathlib import Path

import numpy as np
import torch

from axes import ORDER, OUT, PILOT, WORK, axis

sys.path.insert(0, str(WORK/'scale_swap'))
from ap_stats import bootstrap
sys.path.insert(0, str(WORK/'paired_ranking'))
from measure import iou


def top300(x):
    scores, k = torch.from_numpy(x[:, 4:].copy()).flatten().topk(300)
    k = k.numpy()
    return np.column_stack([x[k//7, :4], scores.numpy(), k % 7]).astype('float32')


def diagnostics(ann, x):
    # All valid GTs. Failure to find a qualified box counts as a failure.
    labels = ann['labels']
    overlap = iou(x[:, :4], ann['bboxes'])
    score = x[:, 4:]
    peak = score.max(1)
    out = np.zeros((7, 4))
    for c in np.unique(labels):
        ids = np.flatnonzero(labels == c)
        winner = ids[overlap[:, ids].argmax(1)]
        for i in ids:
            good = (winner == i) & (overlap[:, i] >= .5)
            q = np.where(good, peak, -1).argmax()
            out[c] += [1, overlap[:, i].max(), good.any(), good.any() and score[q].argmax() == c]
    return out


def measure(raw, items, ids, W):
    out = []
    for t in range(3):
        boxes = {i: top300(x) for i, x in zip(ids, raw[:, t])}
        ap = bootstrap(boxes, items, ids, W)
        data = np.stack([diagnostics(items[i][1][1], x) for i, x in zip(ids, raw[:, t])])
        values = (W @ data.reshape(len(ids), -1)).reshape(len(W), 7, 4)
        gt = values[:, :, :1]
        scores = np.divide(values[:, :, 1:], gt, out=np.full_like(values[:, :, 1:], np.nan), where=gt > 0)
        out.append(np.concatenate([ap[None], 100*scores.transpose(2, 1, 0)]))
    return np.stack(out)


def summarize(values, n, errors):
    def cell(x, ci=False):
        y = x.mean(0)
        if not ci:
            return f'{y[0]:.2f}'
        valid = y[1:][np.isfinite(y[1:])]
        if not len(valid):
            return '样本不足'
        lo, hi = np.percentile(valid, [2.5, 97.5])
        return f'{y[0]:+.2f} [{lo:+.2f}, {hi:+.2f}]'

    labels = {'scale': '仅通道缩放', 'axis': '缩放 + 共同方向', 'rest': '缩放 + 正交余量', 'full': '完整 GIFT',
              'full-axis': '完整减去仅保留共同方向', 'full-rest': '完整减去仅保留正交余量',
              'axis_shapley': '共同方向的平均边际贡献', 'rest_shapley': '正交余量的平均边际贡献',
              'interaction': '两部分交互项'}
    lines = [f'# 源域旋转分支开关实验（{n} 张）', '',
             f'前 128 张晴天图用于估计方向，以下使用另外 {n} 张图。抽查 {len(errors)} 个视图，完整模型与历史缓存的最大绝对差为 {np.max(errors):.6g}。', '',
             '每一行都保留通道缩放。平均边际贡献取另一部分打开与关闭时的增益均值。交互项为两部分同时打开时的增益减去各自单独打开的增益。', '']
    for idx, title in [(0, '七类等权 VOC 11 点 AP50'), (1, '每个标注框的最佳 IoU 乘 100，七类等权'),
                       (3, '有合格框且分类正确的比例，七类等权，单位为百分点')]:
        lines.extend([f'## {title}', '', '| 开关或差值 | 原图 | 低对比度 | 失焦 |', '|---|---:|---:|---:|'])
        for key, name in labels.items():
            cells = [cell(x, key not in ('scale', 'axis', 'rest', 'full')) for x in values[key][:, idx]]
            lines.append('| ' + ' | '.join([name, *cells]) + ' |')
        lines.append('')
    lines.extend(['## 扰动是否改变了两部分的贡献', '',
                  '以下用扰动图的 AP50 平均边际贡献减原图的对应贡献。负值表示贡献缩小。', '',
                  '| 分量 | 低对比度减原图 | 失焦减原图 |', '|---|---:|---:|'])
    for key in ('axis_shapley', 'rest_shapley'):
        a, b, c = values[key][:, 0]
        lines.append(f'| {labels[key]} | {cell(b-a, True)} | {cell(c-a, True)} |')
    lines.extend(['', '括号内为按图配对重采样 1000 次的 95% 区间，缺类的重采样不参与七类均值区间。诊断使用固定的公开权重，不能据此推断重新训练或真实域收益。'])
    dest = OUT/f'检测结果_{n}.md'
    tmp = dest.with_suffix('.tmp')
    tmp.write_text('\n'.join(lines)+'\n')
    tmp.replace(dest)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--count', type=int, default=len(ORDER)-PILOT)
    args = p.parse_args()
    n = args.count
    assert 0 < n <= len(ORDER)-PILOT
    with (WORK/'size_gift/gift_clean.pkl').open('rb') as f:
        dump = pickle.load(f)
    items = sorted(zip(dump['paths'], dump['results']), key=lambda row: Path(row[0]).name)
    u = axis().astype('float32')
    ids = ORDER[PILOT:PILOT+n]
    raw, errors = [], []
    for j in range(0, n, 16):
        with np.load(OUT/f'ablate_{j:04d}.npz') as f:
            np.testing.assert_array_equal(f['idx'][:n-j], ids[j:j+16])
            np.testing.assert_array_equal(f['axes'], u)
            raw.append(f['raw'][:n-j])
            errors.extend(f['errors'])
    raw = np.concatenate(raw)[np.argsort(ids)]
    ids = np.sort(ids)
    print('images, verification views, max error', len(ids), len(errors), np.max(errors))
    counts = np.bincount(np.concatenate([items[i][1][1]['labels'] for i in ids]), minlength=7)
    print('GT', counts)
    if not counts.all():
        raise ValueError('This subset does not contain all seven classes. Increase --count.')
    ref = np.load(WORK/'paired_ranking/gift.npy', mmap_mode='r')
    # Historical GIFT scale-only branch; restore the original image order.
    diag = np.empty_like(ref)
    seen = []
    for path in sorted((WORK/'gift_transfer').glob('part_*.npz')):
        with np.load(path) as f:
            diag[f['idx']] = f['raw'][:, 2]
            seen.extend(f['idx'])
    np.testing.assert_array_equal(sorted(seen), np.arange(len(ORDER)))
    W = np.ones((1001, n), dtype='int32')
    W[1:] = np.random.default_rng(891).multinomial(n, [1/n]*n, size=len(W)-1)
    values = {}
    for name, pred in [('scale', diag[ids]), ('axis', raw[:, 0]), ('rest', raw[:, 1]), ('full', ref[ids])]:
        values[name] = measure(pred, items, ids, W)
        print(name, np.round(values[name][:, :, :, 0].mean(-1), 3).T, flush=True)
    values['full-axis'] = values['full']-values['axis']
    values['full-rest'] = values['full']-values['rest']
    values['axis-scale'] = values['axis']-values['scale']
    values['rest-scale'] = values['rest']-values['scale']
    values['interaction'] = values['full-axis']-values['rest-scale']
    values['axis_shapley'] = (values['full-rest']+values['axis-scale'])/2
    values['rest_shapley'] = (values['full-axis']+values['rest-scale'])/2
    with (OUT/f'detection_{n}.csv').open('w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['comparison', 'view', 'metric', 'mean', 'lo', 'hi', 'valid', 'noncar', *dump['classes']])
        for name, arr in values.items():
            a, b, c = arr
            for view, val in zip(('clean', 'low_contrast', 'defocus', 'low-clean', 'defocus-clean'), [a,b,c,b-a,c-a]):
                for metric, x in zip(('AP50', 'best_iou_x100', 'coverage', 'top1_with_box'), val):
                    avg = x.mean(0)
                    valid = avg[1:][np.isfinite(avg[1:])]
                    ci = np.percentile(valid, [2.5, 97.5]) if len(valid) else [np.nan]*2
                    w.writerow([name, view, metric, avg[0], *ci, len(valid), np.delete(x[:, 0], 2).mean(), *x[:, 0]])
    summarize(values, n, errors)


if __name__ == '__main__':
    main()
