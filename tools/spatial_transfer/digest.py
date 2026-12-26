"""Short human-readable report from the auditable long-form tables."""
import csv
import math


def summarize(out):
    def read(stem):
        with (out/(stem+'.csv')).open() as f:
            return list(csv.DictReader(f))

    def cell(row):
        if not row or not math.isfinite(float(row['estimate'])):
            return '—'
        def fmt(key):
            return f'{100*float(row[key]):+.2f}'
        return f"{fmt('estimate')} [{fmt('lo')}, {fmt('hi')}]"

    counts = read('counts')[-1]
    paired = {(r['metric'],r['weight'],r['read'],r['view'],r['contrast']):r
              for r in read('paired') if r['stage']=='b23'}
    header = {'explore':'前 384 张探索','check':'另 612 张复核','all':'全部 996 张描述统计'}
    title = header.get(out.name,'试运行，尚未完成复核')
    lines = [f'# 空间对应与检测表现（{title}）','',
             f"共 {counts['source_images']} 张晴天图，{counts['eligible_images']} 张含可用目标，"
             f"共 {counts['n']} 个，其中 {counts['peer']} 个有同类干扰。", '',
             '末层原始余弦检索。数值为开启减关闭适配器的百分点差，方括号为按图配对重采样的 95% 区间。'
             '交互项表示改外观后，平移带来的额外变化。', '',
             '| 汇总 | 外观 | 原位精确 | 平移精确 | 精确交互项 | 平移相邻一格内 | 平移框内 | 去均值平移精确 |',
             '|---|---|---:|---:|---:|---:|---:|---:|']
    for weight, title in [('class','类别等权'),('object','目标等权')]:
        for view, name in [('clean','清晰'),('defocus','失焦'),('low_contrast','低对比度'),('color_cast','偏色')]:
            def value(key,contrast='moved',method='cos'):
                return cell(paired.get((key,weight,method,view,contrast)))
            row = [title,name,value('exact','still'),value('exact'),value('exact','interaction'),
                   value('near'),value('inside'),value('exact','moved','centered')]
            lines.append('| '+' | '.join(row)+' |')
    lines.extend(['','## 失焦后，检索变化能否预测原位检测退化','',
                  '仅在清晰平移时两条路径都命中的目标中分组。失去指失焦平移后只有关闭时命中，'
                  '获得指只有开启时命中，保持指两者都命中。按类别、框大小和清晰检测分数分层。', '',
                  '下表用未平移图计算检测变化，数值乘 100。相对项还扣除同一目标关闭适配器时的变化。'
                  '胜率参考前 384 张中的异图同类误检。区间以这组参照为固定值。', '',
                  '| 检索 | 比较 | 匹配数 / 组内总数 | 对照数 | GIFT 真类分变化差 | 相对真类分 | 相对胜率 | 相对最佳 IoU |',
                  '|---|---|---:|---:|---:|---:|---:|---:|'])
    links = {(r['retrieval'],r['case'],r['reference'],r['metric']):r for r in read('association')
             if r['read']=='cos' and r['view']=='defocus' and r['eval_moved']=='0'}
    for k, key in [('exact','精确'),('near','一格内'),('inside','框内')]:
        for a,b,title in [('lost','retained','失去减保持'),('gained','retained','获得减保持'),('lost','gained','失去减获得')]:
            r = links[k,a,b,'gift_true_score']
            row = [key,title,r['n_matched']+' / '+r['n_case'],r['n_control']]
            row.extend(cell(links.get((k,a,b,field))) for field in
                       ('gift_true_score','relative_true_score','relative_win','relative_best_iou'))
            lines.append('| '+' | '.join(row)+' |')
    lines.extend(['','关闭适配器仍共用检测头。分层后可能仍有难度差异，表中关联不能直接解释为因果或 AP 变化。'
                  '稀疏组和缺类情况请结合 counts.csv、paired.csv 和 association.csv 中的样本数及有效重采样次数判断。'])
    tmp = out/'digest.tmp'
    tmp.write_text('\n'.join(lines)+'\n')
    tmp.replace(out/'结果.md')
