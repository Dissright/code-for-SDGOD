"""Image-paired AP, geometry and class comparisons. All control networks are fixed."""
import argparse
import csv
import pickle
from pathlib import Path

import numpy as np

from axes import OUT, WORK, ORDER, PILOT, axis
from detection import measure

DEST = OUT/'controls'
VIEWS = ('clean', 'low_contrast', 'defocus', 'low-clean', 'defocus-clean')
METRICS = ('AP50', 'best_iou_x100', 'coverage', 'top1_with_box')


def write_table(prefix, scores, classes, matched, uniform, errors, n):
    scores['matched'] = np.mean([scores[name] for name in matched], axis=0)
    scores['uniform'] = np.mean([scores[name] for name in uniform], axis=0)
    for key in matched+uniform+['matched', 'uniform', 'full']:
        scores['common-'+key] = scores['common'] - scores[key]
    rows = []
    cells = {}
    for name, arr in scores.items():
        a,b,c = arr
        for view, vals in zip(VIEWS, (a,b,c,b-a,c-a)):
            for metric, x in zip(METRICS, vals):
                keep_all = x.mean(0)
                for group, stat in [('all', keep_all), ('no_motor', np.delete(x, 3, axis=0).mean(0)),
                                    ('no_car', np.delete(x, 2, axis=0).mean(0))]:
                    valid = stat[1:][np.isfinite(stat[1:])]
                    lo, hi = np.percentile(valid, [2.5, 97.5]) if len(valid) else (np.nan, np.nan)
                    rows.append([name, view, metric, group, stat[0], lo, hi, len(valid), *x[:, 0]])
                    cells[name,view,metric,group] = (stat[0], lo, hi)
    with prefix.with_suffix('.csv').open('w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['removed_or_difference','view','metric','class_group','mean','lo','hi','valid',*classes])
        w.writerows(rows)
    lines = [f'# 共同方向与随机方向对照（{n} 张，{len(matched)} 组种子）', '',
             '所有删除都在 32 个投影中各去掉一维，其余五维与通道缩放保留。等能量对照逐投影匹配被删权重的平方范数。先独立评估各随机模型，再平均指标。', '',
             f'复算完整 GIFT 及删除共同方向两种参照共 {len(errors)} 次，框和分数的最大绝对误差为 {np.max(errors):.6g}。', '']
    def fmt(key, view, metric='AP50', group='all'):
        point,lo,hi = cells[key, view, metric, group]
        return f'{point:+.2f} [{lo:+.2f}, {hi:+.2f}]' if key.startswith('common-') else f'{point:.2f}'
    for metric,title in [('AP50','七类等权 AP50'),('best_iou_x100','最佳 IoU 乘 100'),('top1_with_box','有合格框且类别正确的比例（%）')]:
        lines.extend([f'## {title}', '', '| 操作 | 原图 | 低对比度 | 失焦 |', '|---|---:|---:|---:|'])
        names = [('full','完整 GIFT'), ('common','删除共同方向'), ('matched','删除等能量随机方向'),
                 ('uniform','删除均匀随机方向'), ('common-matched','删共同减删等能量随机'),
                 ('common-uniform','删共同减删均匀随机'), ('common-full','删共同减完整 GIFT')]
        for key, label in names:
            lines.append('| '+label+' | '+' | '.join(fmt(key,v,metric) for v in VIEWS[:3])+' |')
        lines.append('')
    lines.extend(['## AP50 敏感性分析', '', '正值表示删共同方向后比删对照方向保留了更多 AP。最后一列衡量这种相对优势是否随失焦增大。', '',
                  '| 对照 | 原图 | 低对比度 | 失焦 | 失焦减原图 |', '|---|---:|---:|---:|---:|'])
    for name in matched+uniform+['matched','uniform']:
        for group in (['all','no_motor','no_car'] if name in ('matched','uniform') else ['all']):
            lines.append('| '+name+' / '+group+' | '+' | '.join(fmt('common-'+name,v,group=group) for v in [*VIEWS[:3], VIEWS[4]])+' |')
    lines.extend(['', '95% 区间按图配对重采样 1000 次，随机方向与模型固定，未覆盖方向抽样、训练及多重比较的不确定性。no_motor 与 no_car 分别去掉 motor 与 car 后重算类别均值。'])
    tmp = prefix.with_suffix('.tmp')
    tmp.write_text('\n'.join(lines)+'\n')
    tmp.replace(prefix.with_suffix('.md'))
    print(prefix, flush=True)
    print('\n'.join(lines[10:16]), flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--seeds', type=int, choices=[1,2,3], default=3)
    p.add_argument('--count', type=int, default=len(ORDER)-PILOT)
    args = p.parse_args()
    n = args.count
    assert 0 < n <= len(ORDER)-PILOT
    with (WORK/'size_gift/gift_clean.pkl').open('rb') as f:
        dump = pickle.load(f)
    items = sorted(zip(dump['paths'],dump['results']), key=lambda row:Path(row[0]).name)
    assert dump['classes'][3]=='motor' and dump['classes'][2]=='car'
    with np.load(DEST/'design.npz') as f:
        names = f['names'].tolist()
        np.testing.assert_allclose(f['axes'][:,0], axis(), atol=1e-7)
        assert np.max(abs(f['shares'][:,1::2]-f['shares'][:,0:1])) < 1e-7
    ids = ORDER[PILOT:PILOT+n]
    ordered = np.sort(ids)
    W = np.ones((1001, n), dtype='int32')
    W[1:] = np.random.default_rng(891).multinomial(n, [1/n]*n, size=len(W)-1)
    errors, scores = [], {}
    def evaluate(key, raw):
        cache = DEST/f'stats_{n}_{key}.npz'
        if cache.exists():
            with np.load(cache) as old:
                np.testing.assert_array_equal(old['ids'], ordered)
                return old['values']
        values = measure(raw, items, ordered, W)
        tmp = cache.with_suffix('.partial.npz')
        np.savez(tmp, ids=ordered, values=values)
        tmp.replace(cache)
        return values
    ref = np.load(WORK/'paired_ranking/gift.npy', mmap_mode='r')
    scores['full'] = evaluate('full', ref[ordered])
    for s in range(args.seeds+1):
        parts = []
        if s:
            pair = names[2*s-1:2*s+1]
            seed = int(pair[0].split('_')[1])
            assert pair == [f'matched_{seed}', f'uniform_{seed}']
        for j in range(0,n,16):
            file = DEST/f'seed{seed}_{j:04d}.npz' if s else OUT/f'ablate_{j:04d}.npz'
            with np.load(file) as f:
                np.testing.assert_array_equal(f['idx'][:n-j],ids[j:j+16])
                if s:
                    assert f['seed'] == seed and f['errors'].shape == (6,11)
                    errors.extend(f['errors'])
                parts.append(f['raw'][:n-j])
        raw = np.concatenate(parts)[np.argsort(ids)]
        if not s:
            scores['common'] = evaluate('common',raw[:,1])
        else:
            for k,key in enumerate(pair):
                scores[key] = evaluate(key,raw[:,k])
    if n == len(ORDER)-PILOT:
        with (OUT/'detection_868.csv').open() as f:
            old = {(r['comparison'],r['view'],r['metric']):float(r['mean']) for r in csv.DictReader(f)}
        for key,prev in [('full','full'),('common','rest')]:
            expected = [[old[prev,v,m] for m in METRICS] for v in VIEWS[:3]]
            np.testing.assert_allclose(scores[key][...,0].mean(-1),expected,atol=1e-6)
    assert np.max(errors,axis=0)[:4].max() < .002 and np.max(errors,axis=0)[4:].max() < 1e-5
    write_table(DEST/f'compare_{n}_{args.seeds}', scores, dump['classes'], names[1:2*args.seeds+1:2],
                names[2:2*args.seeds+1:2], errors, n)


if __name__ == '__main__':
    main()
