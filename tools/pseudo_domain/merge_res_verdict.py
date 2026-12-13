"""Merge 640/960 log + 1280 txt into probe_res_vs_corrupt.txt with verdict."""
import re
from pathlib import Path

ROOT = Path('/data/yanjianhang/Cauvis-main/work_dirs')
log = (ROOT / 'logs_val' / 'probe_res_vs_corrupt.log').read_text()
t1280 = (ROOT / 'probe_res_vs_corrupt_1280.txt').read_text()

row = re.compile(
    r'(\d+)\s+L(\d+)\s+(\S+)\s+\[32-64\):(\s*[\d.]+)/')


def collect(text):
    d = {}
    for line in text.splitlines():
        m = row.search(line)
        if not m:
            continue
        scale, layer, cond = int(m.group(1)), int(m.group(2)), m.group(3)
        acc = float(m.group(4))
        d[(scale, layer, cond)] = acc
    return d


d = {}
d.update(collect(log))
d.update(collect(t1280))

scales = [640, 960, 1280]
layers = [7, 11, 23]
conds = ['clean', 'fog_heavy', 'darken', 'rain_heavy']

lines = [
    'MERGED Resolution vs corruption probe (frozen DINOv2 RoI linear clf)',
    'Sources: logs_val/probe_res_vs_corrupt.log (640/960) + '
    'probe_res_vs_corrupt_1280.txt',
    'Focus: size [32,64) object accuracy (%)',
    '',
]

for layer in layers:
    lines.append(f'--- L{layer} [32,64) ---')
    lines.append(f'{"cond":12s}' + ''.join(f'{s:>8d}' for s in scales))
    for cond in conds:
        rowl = [f'{cond:12s}']
        for s in scales:
            a = d.get((s, layer, cond))
            rowl.append(f'{a:7.1f}' if a is not None else f'{"NA":>7s}')
        lines.append(''.join(rowl))
    lines.append('delta vs 640 (pp):')
    for cond in conds:
        rowl = [f'{cond:12s}']
        base = d.get((640, layer, cond))
        for s in scales:
            a = d.get((s, layer, cond))
            if a is None or base is None:
                rowl.append(f'{"NA":>7s}')
            else:
                rowl.append(f'{a - base:+7.1f}')
        lines.append(''.join(rowl))
    lines.append('retention cond/clean:')
    for cond in conds:
        if cond == 'clean':
            continue
        rowl = [f'{cond:12s}']
        for s in scales:
            c = d.get((s, layer, 'clean'))
            a = d.get((s, layer, cond))
            if a is None or not c:
                rowl.append(f'{"NA":>7s}')
            else:
                rowl.append(f'{a / c:7.2f}')
        lines.append(''.join(rowl))
    lines.append('')

lines.append('========== VERDICT (primary: L23, bin 32-64) ==========')
votes_res = votes_wipe = 0
for cond in ['fog_heavy', 'darken', 'rain_heavy']:
    a0, a1 = d[(640, 23, cond)], d[(1280, 23, cond)]
    c0, c1 = d[(640, 23, 'clean')], d[(1280, 23, 'clean')]
    gain = a1 - a0
    gap0, gap1 = c0 - a0, c1 - a1
    closed = ((gap0 - gap1) / gap0) if gap0 > 5 else (1.0 if gain > 3 else 0.0)
    lines.append(
        f'{cond}: {a0:.1f} -> {a1:.1f} (gain {gain:+.1f} pp); '
        f'gap_to_clean {gap0:.1f} -> {gap1:.1f}; closed={closed:.2f}')
    if gain >= 3 or closed >= 0.30:
        votes_res += 1
        tag = 'leans RESOLUTION'
    else:
        votes_wipe += 1
        tag = 'leans WIPEOUT'
    lines.append(f'  -> {tag}')

if votes_res > votes_wipe:
    verdict = 'RESOLUTION-LIMITED (explanation 1)'
elif votes_wipe > votes_res:
    verdict = 'PIXEL WIPEOUT (explanation 2)'
else:
    verdict = 'MIXED / INCONCLUSIVE'
lines.append(
    f'L23 overall: {verdict} '
    f'(res_votes={votes_res}, wipe_votes={votes_wipe})')
lines.append('')
lines.append('Notes:')
lines.append('- fog_heavy worsens from 640 to 1280 (-7.1 pp).')
lines.append('- darken: 640->960 +6.5 then 1280 falls below 640.')
lines.append('- rain_heavy nearly flat; already close to clean.')
lines.append('- clean flat (~90) across scales.')
lines.append(
    'Implication: raising input resolution does NOT systematically '
    'recover small-object semantics under uniform corruptions.')

out = ROOT / 'probe_res_vs_corrupt.txt'
out.write_text('\n'.join(lines) + '\n')
print(out.read_text())
print('keys', sorted(d.keys())[:20], '... total', len(d))
