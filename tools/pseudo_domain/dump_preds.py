"""Dump per-image ground truth and detections for selected test domains.

``tools/test.py --out`` drops the ground truth, and the bootstrap needs both
sides of every image to resample them together. This runs the same test
dataloader and the same SDGODMetric as ``tools/test.py``, keeps what the
metric keeps plus the image path, and recomputes the metric so the dump can
be checked against the logged numbers before anything is built on it.
"""
import argparse
import pickle

import torch
from mmengine.config import Config
from mmengine.registry import init_default_scope
from mmengine.runner import Runner, load_checkpoint

from mmdet.registry import METRICS, MODELS


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('config')
    p.add_argument('checkpoint')
    p.add_argument('--domains', nargs='+', required=True)
    p.add_argument('--out', required=True)
    p.add_argument('--batch-size', type=int, default=8)
    p.add_argument('--num-workers', type=int, default=8)
    p.add_argument('--data-root', default=None,
                   help='read --domains as <root>/<domain>/VOC2007 folders '
                   'with an ImageSets/Main/val.txt, as written by '
                   'make_pseudo_val.py, instead of the configured test set')
    p.add_argument('--scale', type=int, default=None,
                   help='override the square test Resize, e.g. 960; the '
                   'backbone interpolates its position embedding')
    return p.parse_args()


def main():
    args = parse_args()
    cfg = Config.fromfile(args.config)
    init_default_scope('mmdet')

    loader_cfg = cfg.test_dataloader
    if args.data_root:
        template = loader_cfg.dataset.datasets[0]
        datasets = []
        for dom in args.domains:
            d = template.copy()
            d.data_root = args.data_root.rstrip('/') + '/'
            d.ann_file = f'{dom}/VOC2007/ImageSets/Main/val.txt'
            d.data_prefix = dict(sub_data_root=f'{dom}/VOC2007/')
            datasets.append(d)
        cfg.test_evaluator.dataset_keys = list(args.domains)
        cfg.test_evaluator.pop('mean_used_keys', None)
    else:
        datasets = [d for d in loader_cfg.dataset.datasets
                    if any(k in d.ann_file for k in args.domains)]
    assert len(datasets) == len(args.domains), (
        f'expected {args.domains}, matched '
        f'{[d.ann_file for d in datasets]}')
    if args.scale:
        for d in datasets:
            for t in d.pipeline:
                if t.type == 'Resize':
                    t.scale = (args.scale, args.scale)
    loader_cfg.dataset.datasets = datasets
    loader_cfg.batch_size = args.batch_size
    loader_cfg.num_workers = args.num_workers
    loader = Runner.build_dataloader(loader_cfg)
    print(f'{len(loader.dataset)} images from {args.domains}', flush=True)

    model = MODELS.build(cfg.model)
    load_checkpoint(model, args.checkpoint, map_location='cpu')
    model = model.cuda().eval()

    metric = METRICS.build(cfg.test_evaluator)
    metric.dataset_meta = loader.dataset.metainfo
    paths = []
    with torch.no_grad():
        for i, data in enumerate(loader):
            outputs = model.test_step(data)
            samples = [o.to_dict() for o in outputs]
            metric.process(data, samples)
            paths.extend(s['img_path'] for s in samples)
            if (i + 1) % 100 == 0:
                print(f'  {i + 1}/{len(loader)}', flush=True)

    results = list(metric.results)
    assert len(results) == len(paths)
    with open(args.out, 'wb') as f:
        pickle.dump(dict(paths=paths, results=results,
                         classes=metric.dataset_meta['classes'],
                         eval_mode=metric.eval_mode,
                         iou_thr=metric.iou_thrs[0]), f)
    print(f'wrote {args.out}', flush=True)

    metrics = metric.compute_metrics(results)
    for k, v in metrics.items():
        print(f'{k}: {v:.4f}', flush=True)


if __name__ == '__main__':
    main()
