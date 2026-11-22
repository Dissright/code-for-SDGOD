"""Estimate candidate shift directions from photometric augmentation of the
source images, and score them against the measured source-to-target shifts.

Language covers semantic and style shifts but was measured to miss the two
synthetic target domains, failing for fog even when handed the real CLIP image
shift. Low-level corruption is the complementary source: applying fog or rain
to source images and reading the induced DINOv2 shift needs no target data at
all, and for a target domain that was itself produced by adding fog it should
line up with the generative process directly.

Directions are estimated pairwise, as the mean of (augmented - clean) over the
same images, so any preprocessing bias cancels. An identity transform is
included as a built-in check: its direction has to come out near zero.
"""
import argparse
import os.path as osp
import time

import albumentations as A
import cv2
import numpy as np
import torch
from mmengine.config import Config
from mmengine.registry import init_default_scope
from torch.utils.data import DataLoader, Dataset

from mmdet.registry import MODELS

SOURCE = 'daytime_sunny'
MEAN = np.array([123.675, 116.28, 103.53], np.float32)
STD = np.array([58.395, 57.12, 57.375], np.float32)

TRANSFORMS = {
    'identity': A.NoOp(),
    'fog_light': A.RandomFog(fog_coef_lower=0.2, fog_coef_upper=0.4, p=1.0),
    'fog_heavy': A.RandomFog(fog_coef_lower=0.6, fog_coef_upper=0.9, p=1.0),
    'rain': A.RandomRain(blur_value=3, brightness_coefficient=0.9, p=1.0),
    'rain_heavy': A.RandomRain(
        blur_value=5, brightness_coefficient=0.7, drop_width=2, p=1.0),
    'darken': A.RandomBrightnessContrast(
        brightness_limit=(-0.6, -0.4), contrast_limit=(-0.3, -0.1), p=1.0),
    'darken_rain': A.Compose([
        A.RandomBrightnessContrast(
            brightness_limit=(-0.6, -0.4), contrast_limit=(-0.3, -0.1), p=1.0),
        A.RandomRain(blur_value=3, brightness_coefficient=0.8, p=1.0)]),
    'snow': A.RandomSnow(p=1.0),
    'gauss_noise': A.GaussNoise(var_limit=(50.0, 150.0), p=1.0),
    'motion_blur': A.MotionBlur(blur_limit=(7, 13), p=1.0),
    'iso_noise': A.ISONoise(p=1.0),
}


class AugDataset(Dataset):

    def __init__(self, paths, transform, size=640):
        self.paths = paths
        self.transform = transform
        self.size = size

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        bgr = cv2.imread(self.paths[i])
        bgr = cv2.resize(bgr, (self.size, self.size))
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        rgb = self.transform(image=rgb)['image']
        x = (rgb.astype(np.float32) - MEAN) / STD
        return torch.from_numpy(x).permute(2, 0, 1)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--config',
                   default='configs/cauvis/dinov2_freeze_dinohead_bs2x8_sdgod.py')
    p.add_argument('--feat-dir', default='work_dirs/pseudo_domain')
    p.add_argument('--num-images', type=int, default=1500)
    p.add_argument('--batch-size', type=int, default=8)
    p.add_argument('--num-workers', type=int, default=6)
    p.add_argument('--out', default='work_dirs/pseudo_domain/aug_feats.npz')
    return p.parse_args()


def main():
    args = parse_args()
    t0 = time.time()

    def log(m):
        print(f'[{time.time() - t0:7.1f}s] {m}', flush=True)

    src = np.load(osp.join(args.feat_dir, f'{SOURCE}.npz'), allow_pickle=True)
    all_paths = [str(p) for p in src['paths']]
    idx = np.linspace(0, len(all_paths) - 1, args.num_images).astype(int)
    paths = [all_paths[i] for i in idx]
    log(f'sampled {len(paths)} source images')

    cfg = Config.fromfile(args.config)
    init_default_scope('mmdet')
    model = MODELS.build(cfg.model)
    model.init_weights()
    backbone = model.backbone.cuda().eval()
    del model
    log('backbone ready')

    feats = {}
    for name, tf in TRANSFORMS.items():
        loader = DataLoader(
            AugDataset(paths, tf),
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            shuffle=False)
        out = []
        with torch.no_grad(), torch.autocast('cuda', dtype=torch.float16):
            for x in loader:
                fs = backbone(x.cuda(non_blocking=True))
                s = [torch.cat([f.float().mean(dim=(2, 3)),
                                f.float().std(dim=(2, 3))], dim=1) for f in fs]
                out.append(torch.cat(s, dim=1).cpu().numpy())
        feats[name] = np.concatenate(out).astype(np.float32)
        log(f'{name}: {feats[name].shape}')

    np.savez_compressed(args.out, paths=np.array(paths), **feats)
    log(f'saved to {osp.abspath(args.out)}')


if __name__ == '__main__':
    main()
