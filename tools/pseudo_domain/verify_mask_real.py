"""Real dataloader sample: GT boxes vs HBS mask coverage after resize/flip."""
import os
import sys

import numpy as np
import torch
from mmengine.config import Config
from mmengine.registry import DATASETS, init_default_scope
from PIL import Image
from torch.nn.functional import interpolate

from mmdet.registry import MODELS


def main():
    init_default_scope('mmdet')
    cfg = Config.fromfile('configs/cauvis/sethbs_dinov2_dinohead_4ep_sdgod.py')
    ds = DATASETS.build(cfg.train_dataloader.dataset)
    # Prefer get_data_info (no JPEG decode) to find a non-empty GT index.
    idx = 0
    for i in range(min(2000, len(ds))):
        info = ds.get_data_info(i)
        instances = info.get('instances', None)
        if instances and len(instances) >= 1:
            idx = i
            break
    sample = ds[idx]  # one full pipeline decode only
    inputs = sample['inputs'].unsqueeze(0).cuda().float()
    dsample = sample['data_samples'].to('cuda')
    meta = dsample.metainfo
    print('picked_idx', idx)
    print('img_shape', meta.get('img_shape'), 'pad_shape', meta.get('pad_shape'),
          'ori_shape', meta.get('ori_shape'),
          'batch_input_shape', meta.get('batch_input_shape'),
          'flip', meta.get('flip'), 'scale_factor', meta.get('scale_factor'))
    print('inputs', tuple(inputs.shape))
    boxes = dsample.gt_instances.bboxes
    xyxy = boxes.tensor if hasattr(boxes, 'tensor') else boxes
    print('n_boxes', int(xyxy.shape[0]), 'first', xyxy[0].tolist())

    model = MODELS.build(cfg.model).cuda().eval()
    for p in model.backbone.parameters():
        p.requires_grad = False
    model.backbone.eval()

    mask = model.hbs.build_binary_mask([dsample], inputs)
    H, W = inputs.shape[-2:]
    assert (H, W) == tuple(meta['pad_shape'][:2]) or (
        H, W) == tuple(meta['img_shape'][:2]), (
            H, W, meta.get('pad_shape'), meta.get('img_shape'))
    ok_boxes = True
    for b in range(xyxy.shape[0]):
        x1, y1, x2, y2 = [int(v) for v in xyxy[b].tolist()]
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(W, x2), min(H, y2)
        if x2 <= x1 or y2 <= y1:
            continue
        region = mask[0, 0, y1:y2, x1:x2]
        if region.numel() and float(region.min()) < 1:
            ok_boxes = False
            print('BOX_MISS', b, x1, y1, x2, y2, float(region.min()))
    print('all_box_interiors_filled', ok_boxes, 'mask_sum', float(mask.sum()))

    with torch.no_grad():
        feats = model.extract_feat(inputs)
        hbs_feats = model.hbs.forward(feats, mask)
    all_fg_ok = True
    for i, (f, hf) in enumerate(zip(feats, hbs_feats)):
        m = interpolate(mask, size=f.shape[-2:], mode='nearest')
        fg = m > 0.5
        d_fg = ((f - hf).abs()[fg.expand_as(f)].max().item()
                if fg.any() else 0.0)
        d_bg = ((f - hf).abs()[(~fg).expand_as(f)].max().item()
                if (~fg).any() else 0.0)
        print(f'L{i} {tuple(f.shape)} fgΔ={d_fg:.3e} bgΔ={d_bg:.3e} '
              f'fg_pix={int(fg.sum())}')
        if d_fg > 1e-5:
            all_fg_ok = False
    print('REAL_MASK_OK', ok_boxes and all_fg_ok)

    os.makedirs('work_dirs/verify_ab', exist_ok=True)
    vis = (mask[0, 0].detach().cpu().numpy() * 255).astype('uint8')
    Image.fromarray(vis).save('work_dirs/verify_ab/mask_fullres.png')
    rgb = np.stack([vis] * 3, -1)
    for b in range(min(int(xyxy.shape[0]), 30)):
        x1, y1, x2, y2 = [int(v) for v in xyxy[b].tolist()]
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(W - 1, x2), min(H - 1, y2)
        rgb[y1:y2, max(x1 - 1, 0):min(x1 + 1, W)] = (255, 0, 0)
        rgb[y1:y2, max(x2 - 1, 0):min(x2 + 1, W)] = (255, 0, 0)
        rgb[max(y1 - 1, 0):min(y1 + 1, H), x1:x2] = (255, 0, 0)
        rgb[max(y2 - 1, 0):min(y2 + 1, H), x1:x2] = (255, 0, 0)
    Image.fromarray(rgb).save('work_dirs/verify_ab/mask_with_boxes.png')
    print('saved work_dirs/verify_ab/mask_*.png')


if __name__ == '__main__':
    main()
