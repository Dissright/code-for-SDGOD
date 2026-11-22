"""Build source-only pseudo-target domains for model selection.

Real target scores cannot be used to choose between variants of the method,
so this writes corrupted copies of a fixed subset of the source test split,
laid out like the Diverse-Weather VOC folders so the normal test pipeline can
read them. Everything here was fixed before any model was scored on it:

  near  the three augmentations that were candidates for the direction bank
        but not kept: close relatives of bank directions.
  far   standard corruptions with no counterpart in the bank. Their mean mAP
        is the primary selection score.

Each (corruption, image) pair gets its own seed, so every model sees the same
pixels.
"""
import argparse
import os
import os.path as osp
import random

import albumentations as A
import cv2
import numpy as np

SOURCE = 'daytime_sunny'

NEAR = {
    'fog_heavy': A.RandomFog(fog_coef_lower=0.6, fog_coef_upper=0.9, p=1.0),
    'rain_heavy': A.RandomRain(
        blur_value=5, brightness_coefficient=0.7, drop_width=2, p=1.0),
    'darken': A.RandomBrightnessContrast(
        brightness_limit=(-0.6, -0.4), contrast_limit=(-0.3, -0.1), p=1.0),
}

FAR = {
    'defocus': A.Defocus(radius=(5, 7), alias_blur=(0.1, 0.3), p=1.0),
    'jpeg': A.ImageCompression(quality_lower=8, quality_upper=12, p=1.0),
    'low_contrast': A.RandomBrightnessContrast(
        brightness_limit=(0.0, 0.0), contrast_limit=(-0.65, -0.55), p=1.0),
    'overexpose': A.RandomBrightnessContrast(
        brightness_limit=(0.4, 0.5), contrast_limit=(0.0, 0.0), p=1.0),
    'color_cast': A.RGBShift(r_shift_limit=40, g_shift_limit=40,
                             b_shift_limit=40, p=1.0),
    'pixelate': A.Downscale(scale_min=0.2, scale_max=0.2,
                            interpolation=cv2.INTER_NEAREST, p=1.0),
    'sun_flare': A.RandomSunFlare(flare_roi=(0, 0, 1, 0.5), src_radius=300,
                                  num_flare_circles_lower=4,
                                  num_flare_circles_upper=8, p=1.0),
    'shadow': A.RandomShadow(shadow_roi=(0, 0.3, 1, 1), num_shadows_lower=2,
                             num_shadows_upper=3, shadow_dimension=5, p=1.0),
}

CONDITIONS = {'clean': A.NoOp(), **NEAR, **FAR}


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--data-root', default='data')
    p.add_argument('--out', default='work_dirs/pseudo_val')
    p.add_argument('--num-images', type=int, default=1000)
    p.add_argument('--seed', type=int, default=0)
    return p.parse_args()


def main():
    args = parse_args()
    src = osp.abspath(osp.join(args.data_root, SOURCE, 'VOC2007'))
    with open(osp.join(src, 'ImageSets/Main/test.txt')) as f:
        ids = sorted(x.strip() for x in f if x.strip())
    ids = sorted(np.random.default_rng(args.seed).choice(
        ids, args.num_images, replace=False).tolist())

    for c, (name, transform) in enumerate(CONDITIONS.items()):
        root = osp.join(args.out, name, 'VOC2007')
        os.makedirs(osp.join(root, 'JPEGImages'), exist_ok=True)
        os.makedirs(osp.join(root, 'ImageSets/Main'), exist_ok=True)
        ann = osp.join(root, 'Annotations')
        if not osp.exists(ann):
            os.symlink(osp.join(src, 'Annotations'), ann)
        with open(osp.join(root, 'ImageSets/Main/val.txt'), 'w') as f:
            f.write('\n'.join(ids) + '\n')
        for i, img_id in enumerate(ids):
            random.seed(c * 100003 + i)
            np.random.seed(c * 100003 + i)
            rgb = cv2.cvtColor(
                cv2.imread(osp.join(src, 'JPEGImages', f'{img_id}.jpg')),
                cv2.COLOR_BGR2RGB)
            out = transform(image=rgb)['image']
            cv2.imwrite(osp.join(root, 'JPEGImages', f'{img_id}.jpg'),
                        cv2.cvtColor(out, cv2.COLOR_RGB2BGR),
                        [cv2.IMWRITE_JPEG_QUALITY, 95])
        print(f'{name}: {len(ids)} images', flush=True)


if __name__ == '__main__':
    main()
