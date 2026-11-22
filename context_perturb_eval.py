"""Evaluate SDGOD robustness to context-only, label-preserving perturbations.

This is a diagnostic only: it does not change the model or any checkpoint.
The perturbation is applied outside an expanded union of ground-truth boxes.
"""

import argparse
import os
import os.path as osp
import zlib
from copy import deepcopy

import numpy as np
from mmengine.config import Config
from mmengine.runner import Runner

from mmdet.registry import TRANSFORMS


@TRANSFORMS.register_module()
class ContextOnlyPerturb:
    """Apply a deterministic appearance change outside GT boxes."""

    def __init__(self, mode='adverse', margin=0.15, severity=0.7):
        self.mode = mode
        self.margin = float(margin)
        self.severity = float(severity)

    def transform(self, results):
        image = results['img']
        height, width = image.shape[:2]
        protected = np.zeros((height, width), dtype=bool)
        boxes = results.get('gt_bboxes')
        if boxes is not None:
            for box in np.asarray(boxes):
                x1, y1, x2, y2 = box[:4]
                bw, bh = x2 - x1, y2 - y1
                x1 = max(0, int(x1 - self.margin * bw))
                y1 = max(0, int(y1 - self.margin * bh))
                x2 = min(width, int(x2 + self.margin * bw))
                y2 = min(height, int(y2 + self.margin * bh))
                protected[y1:y2, x1:x2] = True

        outside = ~protected
        image = image.astype(np.float32)
        if self.mode == 'none':
            return results
        if self.mode == 'dark':
            image[outside] = image[outside] * 0.35
        elif self.mode == 'fog':
            image[outside] = image[outside] * 0.45 + 255.0 * 0.55
        elif self.mode == 'rain':
            # Deterministic low-contrast noise approximates a rainy context.
            yy, xx = np.indices((height, width))
            streaks = (((xx * 13 + yy * 7) % 29) == 0).astype(np.float32)
            image[outside] = image[outside] * 0.65
            image[outside] += streaks[outside, None] * 80.0
        elif self.mode == 'adverse':
            # Make a deterministic, scene-dependent adverse-weather context.
            # The object region is restored below, so labels remain valid.
            seed = zlib.crc32(results['img_path'].encode('utf-8'))
            rng = np.random.default_rng(seed)
            airlight = np.array([210.0, 220.0, 225.0], dtype=np.float32)

            # A coarse random map creates smoothly varying haze without an
            # additional OpenCV dependency.
            coarse_h = max(1, (height + 31) // 32)
            coarse_w = max(1, (width + 31) // 32)
            low_frequency = rng.random((coarse_h, coarse_w), dtype=np.float32)
            low_frequency = np.repeat(
                np.repeat(low_frequency, 32, axis=0), 32, axis=1)
            low_frequency = low_frequency[:height, :width]
            distance = 1.0 - np.linspace(0, 1, height, dtype=np.float32)
            haze_alpha = self.severity * (
                0.12 + 0.30 * low_frequency + 0.18 * distance[:, None])
            hazy = image * (1.0 - haze_alpha[..., None]) + \
                airlight * haze_alpha[..., None]

            # Dusk-like illumination and reduced contrast accompany haze.
            hazy = (hazy - 128.0) * (1.0 - 0.35 * self.severity) + 128.0
            hazy *= 1.0 - 0.30 * self.severity

            rain_layer = np.zeros_like(hazy)
            rain_count = int((height * width) / 9000 * (50 + 90 * self.severity))
            for _ in range(rain_count):
                x = int(rng.integers(0, width))
                y = int(rng.integers(0, height))
                length = int(rng.integers(12, 28))
                offsets = np.arange(length)
                xs = x - offsets // 3
                ys = y + offsets
                valid = (xs >= 0) & (xs < width) & (ys >= 0) & (ys < height)
                rain_layer[ys[valid], xs[valid]] = (150, 160, 170)
            perturbed = np.clip(hazy + rain_layer, 0, 255)
            image[outside] = perturbed[outside]
        else:
            raise ValueError(f'Unsupported perturbation mode: {self.mode}')

        results['img'] = np.clip(image, 0, 255).astype(np.uint8)
        return results

    __call__ = transform


def _inject_pipeline(node, transform_cfg, max_images_per_domain=None):
    """Inject the transform into every dataset pipeline in a config tree."""
    if isinstance(node, dict):
        pipeline = node.get('pipeline')
        if isinstance(pipeline, (list, tuple)):
            pipeline = list(pipeline)
            insert_at = len(pipeline)
            for index, item in enumerate(pipeline):
                if isinstance(item, dict) and item.get('type') == 'Resize':
                    insert_at = index
                    break
            pipeline.insert(insert_at, deepcopy(transform_cfg))
            node['pipeline'] = pipeline
        if (max_images_per_domain is not None and
                node.get('type') == 'SdgodDataset'):
            # BaseDetDataset accepts an integer index limit and keeps the
            # first N samples without touching annotation files.
            node['indices'] = int(max_images_per_domain)
        for value in node.values():
            _inject_pipeline(value, transform_cfg, max_images_per_domain)
    elif isinstance(node, list):
        for value in node:
            _inject_pipeline(value, transform_cfg, max_images_per_domain)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('config')
    parser.add_argument('checkpoint')
    parser.add_argument(
        '--mode', choices=['none', 'dark', 'fog', 'rain', 'adverse'],
        default='adverse')
    parser.add_argument('--severity', type=float, default=0.7)
    parser.add_argument('--batch-size', type=int, default=4)
    parser.add_argument('--num-workers', type=int, default=8)
    parser.add_argument(
        '--max-images-per-domain', type=int, default=None,
        help='Keep only the first N images in each SDGOD sub-dataset.')
    parser.add_argument('--work-dir', default=None)
    return parser.parse_args()


def main():
    args = parse_args()
    cfg = Config.fromfile(args.config)
    cfg.load_from = args.checkpoint
    cfg.test_dataloader.batch_size = args.batch_size
    cfg.test_dataloader.num_workers = args.num_workers
    cfg.test_dataloader.persistent_workers = args.num_workers > 0
    if args.work_dir is None:
        cfg.work_dir = osp.join(
            './work_dirs', f'context_eval_{args.mode}')
    else:
        cfg.work_dir = args.work_dir

    _inject_pipeline(
        cfg.test_dataloader.dataset,
        dict(
            type='ContextOnlyPerturb', mode=args.mode, margin=0.15,
            severity=args.severity),
        args.max_images_per_domain)

    runner = Runner.from_cfg(cfg)
    runner.test()


if __name__ == '__main__':
    main()
