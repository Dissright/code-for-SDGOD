"""Tally the BDD-style weather/scene/timeofday attributes carried in the
SDGOD annotations.

The source domain is nominally a single domain, but if its annotations span
several scene or weather values then it already contains labelled
sub-populations, which is exactly the candidate set a worst-group objective
would need. Reading the raw text avoids both XML parsing and the JPEG decode
that XMLDataset performs to recover image sizes.
"""
import argparse
import os.path as osp
import re
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

DOMAINS = ['daytime_sunny', 'daytime_foggy', 'dusk_rainy', 'night_rainy', 'Night-Sunny']
FIELDS = ['weather', 'scene', 'timeofday']
PATTERNS = {f: re.compile(f'<{f}>(.*?)</{f}>') for f in FIELDS}


def read_one(path):
    try:
        with open(path, 'r', errors='ignore') as fh:
            text = fh.read(2048)
    except OSError:
        return None
    out = {}
    for f, pat in PATTERNS.items():
        m = pat.search(text)
        out[f] = m.group(1) if m else '<missing>'
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--data-root', default='data')
    p.add_argument('--split', default='train')
    p.add_argument('--workers', type=int, default=32)
    args = p.parse_args()

    for domain in DOMAINS:
        ann_file = osp.join(args.data_root, domain, 'VOC2007/ImageSets/Main',
                            f'{args.split}.txt')
        if not osp.exists(ann_file):
            print(f'\n### {domain}: no {args.split} split')
            continue
        with open(ann_file) as fh:
            ids = [line.strip() for line in fh if line.strip()]
        paths = [
            osp.join(args.data_root, domain, 'VOC2007/Annotations', f'{i}.xml')
            for i in ids
        ]
        with ThreadPoolExecutor(args.workers) as pool:
            recs = [r for r in pool.map(read_one, paths) if r is not None]

        print(f'\n### {domain} ({len(recs)} images)')
        for f in FIELDS:
            counts = Counter(r[f] for r in recs).most_common()
            total = sum(c for _, c in counts)
            line = '  '.join(f'{v}={c} ({100 * c / total:.1f}%)' for v, c in counts)
            print(f'  {f:<11}: {line}')
        combo = Counter(tuple(r[f] for f in FIELDS) for r in recs).most_common(12)
        print(f'  top combos ({len(set(tuple(r[f] for f in FIELDS) for r in recs))} distinct):')
        for vals, c in combo:
            print(f'    {" / ".join(vals):<48} {c:>6} ({100 * c / len(recs):.1f}%)')


if __name__ == '__main__':
    main()
