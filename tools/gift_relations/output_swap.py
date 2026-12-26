"""Swap final scores and boxes only within the same decoder initialization."""
import csv
import pickle
from pathlib import Path
import numpy as np
from relations import OUT, WORK, VIEWS, ORDER
from cross_report import NAMES, bootstrap, top300
from errors import label_detections, groups, ap

CACHE = Path('/dev/shm/gift_relations_yanjianhang_128_996')
IDS = ORDER[128:]


def load_data():
    with (WORK/'size_gift/gift_clean.pkl').open('rb') as f:
        d = pickle.load(f)
    items = sorted(zip(d['paths'], d['results']), key=lambda x: Path(x[0]).name)
    raw = np.empty((len(IDS), 2, 7, 900, 11), 'float32')
    for j in range(0, len(IDS), 8):
        with np.load(CACHE/f'cross_{128+j:04d}.npz') as z:
            np.testing.assert_array_equal(z['idx'], IDS[j:j+8])
            assert np.max(z['errors']) == 0
            raw[j:j+8] = z['raw']
    assert np.isfinite(raw).all()
    w = np.ones((2001, len(IDS)), dtype='int32')
    w[1:] = np.random.default_rng(7341).multinomial(len(IDS), np.full(len(IDS), 1/len(IDS)), size=2000)
    return items, list(d['classes']), raw, w


def stats(y):
    return [y[0], *np.nanpercentile(y[1:], [2.5, 97.5])]


def rank_stats(boxes, items, classes, expected):
    records = [[] for _ in classes]
    for i in IDS:
        q = boxes[i]
        for c, s, tag, n in label_detections(items[i][1][1], [q[q[:, 5] == k, :5] for k in range(7)]):
            records[c].append((s, tag, n))
    for c, rows in enumerate(records):
        scores, tags, counts = zip(*rows)
        gt = sum(counts)
        t = np.concatenate(tags)[np.argsort(-np.concatenate(scores))]
        t = t[t != 6]
        hit = t == 0
        np.testing.assert_allclose(ap(hit, gt), expected[c], atol=5e-5)
        prec = hit.cumsum()/np.arange(1, len(t)+1)
        continuous = np.maximum.accumulate(prec[::-1])[::-1][hit].sum()*100/gt
        # Equal prediction budget per class, independent of score calibration.
        yield [classes[c], gt, expected[c], continuous, *(100*np.bincount(t[:gt], minlength=6)/gt)]


def main():
    items, classes, raw, w = load_data()
    with (OUT/'cross_report_128_996.csv').open() as f:
        historical = {(r['view'], r['contrast'], r['group']): float(r['estimate'])
                      for r in csv.DictReader(f) if r['selection'] == 'detector'}
    rows, ranked = [], []
    for t, view in enumerate(VIEWS[1:3]):
        for ref, modes in [('0', '0AB'), ('A', 'AB'), ('B', 'AB')]:
            table = {}
            for score in modes:
                for box in modes:
                    s, b = [NAMES.index(ref+k) for k in (score, box)]
                    boxes = {i: top300(np.column_stack([x[b, :, :4], x[s, :, 4:]]))
                             for i, x in zip(IDS, raw[:, t])}
                    y = bootstrap(boxes, items, IDS, w)
                    if s == b:
                        np.testing.assert_allclose(y[:, 0], [historical[view, ref+score, c] for c in classes], atol=1e-7)
                    table[score+box] = np.vstack([y, y.mean(0)])
                    ranked.extend([view, ref, score, box, *r] for r in rank_stats(boxes, items, classes, y[:, 0]))
                    print(view, ref, score+box, round(y[:, 0].mean(), 3), flush=True)
            def emit(pair, term, y):
                for c, values in zip(classes+['macro'], y):
                    rows.append([view, ref, pair, term, c, *stats(values)])
            for code, y in table.items():
                emit(code, 'ap', y)
            for a, b in (['0A', '0B', 'AB'] if ref == '0' else ['AB']):
                aa, ab, ba, bb = (table[k] for k in (a+a, a+b, b+a, b+b))
                scores = (ba-aa + bb-ab)/2
                coords = (ab-aa + bb-ba)/2
                np.testing.assert_allclose(scores+coords, bb-aa, atol=1e-9)
                for term, y in [('total', bb-aa), ('scores', scores), ('boxes', coords),
                                ('interaction', bb-ba-ab+aa), ('scores_first', ba-aa), ('boxes_first', ab-aa)]:
                    emit(a+b, term, y)
                    if term in ('scores', 'boxes', 'total'):
                        print(view, ref, a+b, term, np.round(stats(y[-1]), 3), flush=True)
    for name, header, data in [('output_swap', ['view','ref','pair','term','class','value','lo','hi'], rows),
                               ('output_rank', ['view','ref','scores','boxes','class','gt','ap11','ap_all',*groups[:6]], ranked)]:
        with (OUT/f'{name}.csv').open('w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(header)
            writer.writerows(data)


if __name__ == '__main__':
    main()
