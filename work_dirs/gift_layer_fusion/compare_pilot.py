"""Compare checkpoints' source metrics using the same AP50 log fields."""
import csv
import re
from pathlib import Path

OUT = Path(__file__).resolve().parent
VIEWS = ('clean', 'defocus', 'jpeg', 'color_cast')


def evaluate_log(path):
    pattern = re.compile(r'pascal_voc/(\w+)_AP50: ([\d.]+)')
    lines = path.read_text().splitlines()
    results = [dict(pattern.findall(line)) for line in lines if 'Epoch(val)' in line]
    metrics = next(row for row in reversed(results) if set(VIEWS).issubset(row))
    return {key: 100 * float(metrics[key]) for key in VIEWS}


def main():
    with (OUT/'public_gift_source_cached.csv').open() as f:
        start = {row['view']: float(row['mAP50']) for row in csv.DictReader(f)}
    a = evaluate_log(OUT/'self/console.log')
    b = evaluate_log(OUT/'add_retry_gpu7.log')
    rows = [dict(view=v, public_gift=start.get(v,''), self=a[v], add=b[v],
                 add_minus_self=b[v]-a[v]) for v in VIEWS]
    for label,channels in [('three_corruptions',VIEWS[1:]),('four_views',VIEWS)]:
        x,y=(sum(values[v] for v in channels)/len(channels) for values in (a,b))
        rows.append(dict(view=label,public_gift='',self=x,add=y,add_minus_self=y-x))
    with (OUT/'pilot_comparison.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    for r in rows:
        print(r)


if __name__ == '__main__':
    main()
