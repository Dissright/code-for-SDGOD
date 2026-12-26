"""Render a compact table only after both AP implementations agree."""
import csv
import sys
from pathlib import Path

from structure import OUT, MODES, GAINS, VIEWS

LABELS = {'sym':'去掉反对称项','project':'统一子空间缩放','reverse':'反转旋转方向',
          'weak':'旋转幅度 × 0.9','strong':'旋转幅度 × 1.1','full':'完整 GIFT'}


def table(split):
    gain=split.startswith('gain/')
    modes=tuple(GAINS) if gain else MODES
    with (OUT/f'{split}.csv').open() as f:
        scores={(r['comparison'],r['view']):float(r['ap50']) for r in csv.DictReader(f)}
    with (OUT/f'{split}_sensitivity.csv').open() as f:
        stats={(r['comparison'],r['view'],r['metric']):r for r in csv.DictReader(f)}
    def interval(c,v,metric):
        r=stats[c,v,metric]
        return '{:+.2f} [{:+.2f}, {:+.2f}]'.format(*(float(r[k]) for k in ('delta','lo','hi')))
    lines=['| 配置 | 原图 | 低对比度 | 失焦 |','|---|---:|---:|---:|']
    for key in ('full',)+modes:
        lines.append('| '+LABELS[key]+' | '+' | '.join(f'{scores[key,v]:.2f}' for v in VIEWS)+' |')
    for metric,title in [('voc','七类等权 VOC 11 点 AP50'),('integral','连续积分 AP50')]:
        lines+=['',f'### {title} 的配对差值','','| 干预减完整 GIFT | 原图 | 低对比度 | 失焦 | 失焦增益减原图增益 |',
                '|---|---:|---:|---:|---:|']
        for key in modes:
            cells=[interval(key+'-full',v,metric) for v in (*VIEWS,'defocus-clean')]
            lines.append('| '+LABELS[key]+' | '+' | '.join(cells)+' |')
    lines+=['','### 逐类剔除后的敏感性','','每次去掉七类中的一类，重新计算剩余六类等权 AP50 的变化。下表为七次差值的最小值到最大值。范围跨零表示方向受类别构成影响。',
            '', '| 干预减完整 GIFT | 原图 | 低对比度 | 失焦 |','|---|---:|---:|---:|']
    for key in modes:
        cells=[]
        for v in VIEWS:
            r=stats[key+'-full',v,'voc']
            cells.append('{:+.2f} 至 {:+.2f}'.format(float(r['drop_class_min']),float(r['drop_class_max'])))
        lines.append('| '+LABELS[key]+' | '+' | '.join(cells)+' |')
    return lines


def main(gain):
    dest=OUT/'gain' if gain else OUT
    name='旋转幅度' if gain else '旋转结构'
    header='排除梯度分析中出现过的图片，保留 977 张' if gain else '排除初查的 128 张，保留 868 张'
    lines=[f'# GIFT {name}对照','', '固定公开权重，保留原通道缩放、门控和检测头。只使用晴天源域验证图与同图扰动。方括号为按图配对重采样 1,000 次的 95% 百分位区间。没有校正多重比较，区间不包括重复训练的变化。',
           '', f'## 主分析（{header}）','',*table('gain/independent' if gain else 'heldout'),
           '', '## 全部 996 张（包含主分析样本）','',*table('gain/all' if gain else 'all')]
    path=dest/'检测结果.md'
    tmp=path.with_suffix('.tmp')
    tmp.write_text(chr(10).join(lines)+chr(10))
    tmp.replace(path)


if __name__=='__main__':
    main('--gain' in sys.argv)
