"""Extract frozen-DINOv2 style descriptors for SDGOD domains.

The descriptor is the per-level channel mean and std over the spatial grid,
which is the standard stand-in for "style" and is what a latent-domain
clustering step would have to separate. The semantic mean-pooled token is
stored alongside it so that the clustering can be checked against a descriptor
that carries content rather than style.
"""
import argparse
import os.path as osp
import time

import numpy as np
import torch
from mmengine.config import Config
from mmengine.dataset import pseudo_collate
from mmengine.registry import init_default_scope
from mmengine.runner import load_checkpoint
from torch.utils.data import DataLoader

from mmdet.registry import DATASETS, MODELS


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--config', default='configs/cauvis/dinov2_freeze_dinohead_bs2x8_sdgod.py')
    p.add_argument('--checkpoint', default=None)
    p.add_argument('--domain', required=True)
    p.add_argument('--split', default='train')
    p.add_argument('--max-images', type=int, default=0)
    p.add_argument('--batch-size', type=int, default=8)
    p.add_argument('--num-workers', type=int, default=8)
    p.add_argument('--out', required=True)
    return p.parse_args()


def build_dataset(cfg, domain, split, max_images):
    ds_cfg = dict(
        type='SdgodDataset',
        data_root=cfg.get('data_root', 'data/'),
        ann_file=f'{domain}/VOC2007/ImageSets/Main/{split}.txt',
        data_prefix=dict(sub_data_root=f'{domain}/VOC2007/'),
        # Match the training-time filter so the clustering sees the same
        # population that a worst-group objective would reweight.
        filter_cfg=dict(filter_empty_gt=False),
        pipeline=cfg.test_pipeline,
        test_mode=True)
    dataset = DATASETS.build(ds_cfg)
    if max_images and len(dataset) > max_images:
        # Deterministic stride keeps the subsample spread over the whole list
        # rather than clumped at the front, where VOC ids are often ordered.
        idx = np.linspace(0, len(dataset) - 1, max_images).astype(np.int64)
        dataset = torch.utils.data.Subset(dataset, idx.tolist())
    return dataset


def main():
    args = parse_args()
    t0 = time.time()

    def log(msg):
        print(f'[{time.time() - t0:7.1f}s] {msg}', flush=True)

    cfg = Config.fromfile(args.config)
    init_default_scope('mmdet')

    # VOC-style init parses one XML per image, so this stage alone takes
    # minutes on the larger splits and is worth timing separately.
    log(f'building dataset {args.domain}/{args.split} ...')
    dataset = build_dataset(cfg, args.domain, args.split, args.max_images)
    log(f'dataset ready: {len(dataset)} images')
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        shuffle=False,
        collate_fn=pseudo_collate)

    log('building model ...')
    model = MODELS.build(cfg.model)
    if args.checkpoint:
        load_checkpoint(model, args.checkpoint, map_location='cpu')
    else:
        model.init_weights()
    model = model.cuda().eval()
    log('model ready')
    preproc = model.data_preprocessor
    backbone = model.backbone

    style, semantic, paths = [], [], []
    with torch.no_grad(), torch.autocast('cuda', dtype=torch.float16):
        for i, batch in enumerate(loader):
            data = preproc(batch, training=False)
            feats = backbone(data['inputs'].cuda(non_blocking=True))
            s, m = [], []
            for f in feats:
                f = f.float()
                s.append(torch.cat([f.mean(dim=(2, 3)), f.std(dim=(2, 3))], dim=1))
                m.append(f.mean(dim=(2, 3)))
            style.append(torch.cat(s, dim=1).cpu().numpy())
            semantic.append(m[-1].cpu().numpy())
            paths += [d.img_path for d in data['data_samples']]
            if i % 50 == 0:
                log(f'{args.domain}/{args.split} {i * args.batch_size}/{len(dataset)}')

    style = np.concatenate(style).astype(np.float32)
    semantic = np.concatenate(semantic).astype(np.float32)
    np.savez_compressed(
        args.out,
        style=style,
        semantic=semantic,
        paths=np.array(paths),
        domain=args.domain,
        split=args.split)
    print(f'saved {style.shape} style / {semantic.shape} semantic to {osp.abspath(args.out)}')


if __name__ == '__main__':
    main()
