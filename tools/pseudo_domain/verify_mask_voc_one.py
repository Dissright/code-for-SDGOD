"""One VOC image through Resize+forced Flip; verify HBS mask vs GT boxes."""
import os
import sys
import xml.etree.ElementTree as ET

import numpy as np
import torch
from mmcv.image import imread
from mmengine.config import Config
from mmengine.registry import init_default_scope
from mmengine.structures import InstanceData
from PIL import Image as PILImage
from torch.nn.functional import interpolate

from mmdet.datasets.transforms import RandomFlip as DetFlip
from mmdet.datasets.transforms import Resize as DetResize
from mmdet.registry import MODELS
from mmdet.structures import DetDataSample


def load_voc(img_path, xml_path):
    img = imread(img_path)
    h0, w0 = img.shape[:2]
    root = ET.parse(xml_path).getroot()
    boxes, labels = [], []
    for obj in root.findall('object'):
        b = obj.find('bndbox')
        boxes.append([
            float(b.find('xmin').text),
            float(b.find('ymin').text),
            float(b.find('xmax').text),
            float(b.find('ymax').text),
        ])
        labels.append(0)
    return img, (h0, w0), np.array(boxes, dtype=np.float32), labels


def main(img_path, xml_path):
    img, (h0, w0), boxes, labels = load_voc(img_path, xml_path)
    print('ori', w0, h0, 'nbox', len(boxes), flush=True)
    results = dict(
        img=img,
        img_shape=(h0, w0),
        ori_shape=(h0, w0),
        gt_bboxes=boxes,
        gt_bboxes_labels=np.array(labels),
        gt_ignore_flags=np.zeros(len(boxes), dtype=bool),
    )
    results = DetResize(scale=(640, 640), keep_ratio=False)(results)
    results = DetFlip(prob=1.0)(results)
    print('after_aug img_shape', results['img_shape'], 'flip',
          results.get('flip'), 'gt0', results['gt_bboxes'][0], flush=True)

    img_t = torch.from_numpy(np.ascontiguousarray(results['img'])).permute(
        2, 0, 1).float().unsqueeze(0)
    H, W = img_t.shape[-2:]
    ds = DetDataSample()
    ds.set_metainfo(
        dict(
            img_shape=(H, W),
            ori_shape=(h0, w0),
            pad_shape=(H, W),
            batch_input_shape=(H, W),
            flip=True,
            flip_direction='horizontal',
        ))
    gt = InstanceData()
    gt.bboxes = torch.tensor(results['gt_bboxes'], dtype=torch.float32)
    gt.labels = torch.tensor(labels, dtype=torch.long)
    ds.gt_instances = gt

    init_default_scope('mmdet')
    cfg = Config.fromfile('configs/cauvis/sethbs_dinov2_dinohead_4ep_sdgod.py')
    model = MODELS.build(cfg.model).cuda().eval()
    for p in model.backbone.parameters():
        p.requires_grad = False
    model.backbone.eval()

    batch = model.data_preprocessor(
        dict(inputs=img_t, data_samples=[ds]), training=True)
    inputs = batch['inputs'].cuda()
    samples = [s.to('cuda') for s in batch['data_samples']]
    print('preproc', tuple(inputs.shape), 'pad', samples[0].pad_shape,
          'img', samples[0].img_shape, flush=True)

    mask = model.hbs.build_binary_mask(samples, inputs)
    xyxy = samples[0].gt_instances.bboxes
    xyxy = xyxy.tensor if hasattr(xyxy, 'tensor') else xyxy
    ok = True
    Hh, Ww = inputs.shape[-2:]
    for b in range(xyxy.shape[0]):
        x1, y1, x2, y2 = [int(v) for v in xyxy[b].tolist()]
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(Ww, x2), min(Hh, y2)
        if x2 <= x1 or y2 <= y1:
            continue
        if float(mask[0, 0, y1:y2, x1:x2].min()) < 1:
            ok = False
            print('MISS', b, x1, y1, x2, y2, flush=True)
    print('box_fill_ok', ok, 'mask_sum', float(mask.sum()), flush=True)

    with torch.no_grad():
        feats = model.extract_feat(inputs)
        hbs_feats = model.hbs.forward(feats, mask)
    fg_ok = True
    for i, (f, hf) in enumerate(zip(feats, hbs_feats)):
        m = interpolate(mask, size=f.shape[-2:], mode='nearest')
        fg = m > 0.5
        d_fg = ((f - hf).abs()[fg.expand_as(f)].max().item()
                if fg.any() else 0.0)
        d_bg = ((f - hf).abs()[(~fg).expand_as(f)].max().item()
                if (~fg).any() else 0.0)
        print(f'L{i} fgΔ={d_fg:.3e} bgΔ={d_bg:.3e}', flush=True)
        if d_fg > 1e-5:
            fg_ok = False
    print('REAL_FLIP_MASK_OK', ok and fg_ok, flush=True)

    os.makedirs('work_dirs/verify_ab', exist_ok=True)
    vis = (mask[0, 0].detach().cpu().numpy() * 255).astype('uint8')
    PILImage.fromarray(vis).save('work_dirs/verify_ab/mask_fullres.png')
    rgb = np.stack([vis] * 3, -1)
    for b in range(min(int(xyxy.shape[0]), 30)):
        x1, y1, x2, y2 = [int(v) for v in xyxy[b].tolist()]
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(Ww - 1, x2), min(Hh - 1, y2)
        rgb[y1:y2, max(x1 - 1, 0):x1 + 1] = (255, 0, 0)
        rgb[y1:y2, max(x2 - 1, 0):x2 + 1] = (255, 0, 0)
        rgb[max(y1 - 1, 0):y1 + 1, x1:x2] = (255, 0, 0)
        rgb[max(y2 - 1, 0):y2 + 1, x1:x2] = (255, 0, 0)
    PILImage.fromarray(rgb).save('work_dirs/verify_ab/mask_with_boxes.png')
    print('saved pngs', flush=True)


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2])
