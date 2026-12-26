"""Audit VOC false positives from both SDGOD prediction dumps."""
import csv
import json
import pickle
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[1]
sys.path.insert(0, str(OUT.parent / 'query_stages'))
from errors import ap, label_detections, overlap

TARGETS = {'person': 5, 'truck': 2}
MODELS = {'base': 'size_12ep', 'gift': 'size_gift'}
LIMITS = (10, 50, 100, 500)
SAMPLES = 12


def save_csv(name, rows):
    with (OUT / name).open('w', newline='') as file:
        writer = csv.DictWriter(file, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def read(model, split):
    with (OUT.parent / MODELS[model] / f'{model}_{split}.pkl').open('rb') as file:
        data = pickle.load(file)
    paths = [str((ROOT / p).relative_to(ROOT)) for p in data['paths']]
    assert len(set(paths)) == len(paths)
    return dict(zip(paths, data['results'])), tuple(data['classes'])


def collection(dump, classes):
    by = defaultdict(list)
    for path, (_, ann, dets) in dump.items():
        domain = Path(path).parents[2].name
        for c, scores, tags, gt_count in label_detections(ann, dets):
            name = classes[c]
            if name not in TARGETS:
                continue
            by[domain, name].append((path, scores, tags, gt_count))
    return by


def sorted_records(recs):
    scores = np.concatenate([r[1] for r in recs])
    tags = np.concatenate([r[2] for r in recs])
    img = np.repeat(np.arange(len(recs)), [len(r[1]) for r in recs])
    loc = np.concatenate([np.arange(len(r[1])) for r in recs])
    order = np.argsort(-scores)
    order = order[tags[order] != 6]
    return scores[order], tags[order], img[order], loc[order], sum(r[3] for r in recs)


def metadata(pred, ann, pred_cls, error_type, classes):
    gt = ann['bboxes']
    ignored = ann['bboxes_ignore']
    combined = np.concatenate((gt, ignored))
    labels = np.concatenate((ann['labels'], ann['labels_ignore']))
    ious = overlap(pred[None], combined)[0]
    labels_match = np.arange(len(gt))[ann['labels'] != pred_cls]
    if error_type == 2:
        matched = labels_match[ious[labels_match].argmax()]
        assert ious[matched] >= .5
    else:
        matched = int(ious.argmax()) if len(ious) else -1
    areas = np.maximum(combined[:, 2:]-combined[:, :2]+1, 0).prod(1)
    wh = np.maximum(np.minimum(pred[2:4], combined[:, 2:])-
                    np.maximum(pred[:2], combined[:, :2])+1, 0)
    intersection = wh.prod(1)
    contained = intersection / np.maximum(areas, 1e-6)
    # A tiny ignored person can have low IoU with a loose box.
    flagged = ((labels == pred_cls) & (contained >= .6) &
               (intersection >= .1 * (pred[2:4]-pred[:2]+1).prod()))
    return dict(gt_index=int(matched),
                gt_class=classes[labels[matched]] if matched >= 0 else '',
                gt_ignored=bool(matched >= len(gt)) if matched >= 0 else False,
                gt_iou=float(ious[matched]) if matched >= 0 else 0.,
                max_ignore_iou=float(ious[len(gt):].max(initial=0)),
                contains_same_valid=int(flagged[:len(gt)].sum()),
                contains_same_ignored=int(flagged[len(gt):].sum()))


def ranked_audit(model, groups, dumps, classes):
    overview, directions, examples, cross = [], [], [], []
    other = 'base' if model == 'gift' else 'gift'
    for (domain, name), recs in groups.items():
        scores, tags, imgs, locs, n_gt = sorted_records(recs)
        cls = classes.index(name)
        tag = TARGETS[name]
        cases = np.flatnonzero(tags == tag)
        valid = tags == 0
        start = ap(valid, n_gt)
        all_gain = ap(valid[tags != tag], n_gt) - start
        results = dict(model=model, domain=domain, case=name, gt=n_gt, ap=start,
                       num_error=len(cases), oracle_gain=all_gain)
        for lim in LIMITS:
            ids = cases[:lim]
            keep = np.ones(len(tags), bool)
            keep[ids] = False
            results[f'remove_{lim}_gain'] = ap(valid[keep], n_gt) - start
        last_tp = np.flatnonzero(valid)
        results['error_before_10pct_recall'] = int((cases < last_tp[min(int(np.ceil(n_gt*.1))-1,len(last_tp)-1)]).sum())
        results['error_before_50pct_recall'] = int((cases < last_tp[min(int(np.ceil(n_gt*.5))-1,len(last_tp)-1)]).sum())
        results['before_50pct_recall_per_gt'] = results['error_before_50pct_recall']/n_gt
        results['n_score_ge_05'] = int((scores[cases] >= .5).sum())
        unique, sample, hits = set(), [], Counter()
        direction_masks = defaultdict(list)
        direction_gt = defaultdict(set)
        for n, rank in enumerate(cases, start=1):
            path = recs[imgs[rank]][0]
            _, ann, dets = dumps[model][path]
            pred = dets[cls][locs[rank]]
            if name == 'truck' or n <= 500:
                m = metadata(pred, ann, cls, tag, classes)
            if name == 'truck':
                direction_masks[m['gt_class']].append(rank)
                direction_gt[m['gt_class']].add((path, m['gt_index']))
            if n <= 100:
                pd = dumps[other][path][2][cls]
                same = overlap(pred[None], pd)[0] >= .5
                value = float(pd[same, 4].max(initial=0))
                hits['paired_detection_iou50'] += bool(same.any())
                hits['paired_detection_score05'] += value >= .5
                hits['same_valid_contained'] += bool(m['contains_same_valid'])
                hits['same_ignored_contained'] += bool(m['contains_same_ignored'])
                hits['ignore_iou_ge_01'] += m['max_ignore_iou'] >= .1
            if len(sample) >= SAMPLES or path in unique:
                continue
            if name == 'person' and n > 500:
                break
            unique.add(path)
            pd = dumps[other][path][2][cls]
            ov = overlap(pred[None], pd)[0]
            hit = ov >= .5
            other_score = float(pd[hit, 4].max(initial=0))
            target = int(m['gt_index'])
            gt = np.concatenate((ann['bboxes'], ann['bboxes_ignore']))
            assigned_box = gt[target].tolist() if target >= 0 else []
            correct_score = 0.
            if name == 'truck':
                correct = dets[classes.index(m['gt_class'])]
                match = overlap(gt[target:target+1], correct)[0] >= .5
                correct_score = float(correct[match,4].max(initial=0))
            sample.append(dict(model=model, domain=domain, case=name, path=path,
                               type_rank=n, class_rank=int(rank)+1,
                               score=float(scores[rank]), other_score=other_score,
                               correct_class_score=correct_score,
                               box=json.dumps(pred[:4].tolist()),
                               gt_box=json.dumps(assigned_box), **m))
        top50, top100 = set(cases[:50]), set(cases[:100])
        results['n_top100'] = len(top100)
        results['n_example_images'] = len(sample)
        overview.append(results)
        examples.extend(sample)
        cross.append(dict(model=model,domain=domain,case=name,n=min(100,len(cases)),
                          **{k:hits[k] for k in ('paired_detection_iou50',
                                                'paired_detection_score05',
                                                'same_valid_contained',
                                                'same_ignored_contained',
                                                'ignore_iou_ge_01')}))
        for actual, ids in sorted(direction_masks.items()):
            keep = np.ones(len(tags), bool)
            keep[ids] = False
            directions.append(dict(model=model,domain=domain,true_label=actual,pred_label=name,
                                   count=len(ids),unique_gt=len(direction_gt[actual]),
                                   top50=sum(rank in top50 for rank in ids),
                                   top100=sum(rank in top100 for rank in ids),
                                   score_ge_05=int((scores[ids]>=.5).sum()),
                                   remove_direction_gain=ap(valid[keep],n_gt)-start))
    return overview, directions, examples, cross


def main():
    rows = [[],[],[],[]]
    for split in ('clean','fdn','ns'):
        dumps = {}
        for m in MODELS:
            dumps[m], classes = read(m, split)
        assert dumps['base'].keys() == dumps['gift'].keys()
        for path, (_, ann, _) in dumps['gift'].items():
            ref = dumps['base'][path][1]
            assert all(np.array_equal(ann[k],ref[k]) for k in ann), path
        for model in MODELS:
            groups = collection(dumps[model], classes)
            for to, part in zip(rows, ranked_audit(model,groups,dumps,classes)):
                to.extend(part)
            print(model,split,'complete',flush=True)
    for name, result in zip(('impact.csv','truck_directions.csv','examples.csv','cross_model.csv'),rows):
        save_csv(name,result)


if __name__ == '__main__':
    main()
