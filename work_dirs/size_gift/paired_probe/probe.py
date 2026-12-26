"""Paired source-only foreground/background probe for the released GIFT backbone."""
import csv
import pickle
from pathlib import Path

from idle_gpu import pick_idle_gpu

if __name__ == "__main__":
    pick_idle_gpu()

import cv2
import numpy as np
import torch
from mmengine.config import Config
from mmengine.registry import init_default_scope
from torchvision.ops import roi_align

from gift.inject_gift import ResidualGIFTInjectedLinear
from mmdet.registry import MODELS

ROOT = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parent
GIFT = ROOT.parent / 'GIFT'
VIEWS = ('clean', 'low_contrast', 'defocus')


def pair_boxes(ann, width, height, rng):
    # Use only immediate neighbours of the same size. Include ignored GT when excluding background.
    blockers = np.concatenate((ann['bboxes'], ann['bboxes_ignore']))
    objects, neighbours, labels = [], [], []
    for box, label in zip(ann['bboxes'], ann['labels']):
        bw, bh = box[2:] - box[:2]
        offsets = ((bw+2,0), (-bw-2,0), (0,bh+2), (0,-bh-2))
        for j in rng.permutation(4):
            dx, dy = offsets[j]
            bg = box + np.array([dx, dy, dx, dy], np.float32)
            if min(bg[:2]) < 0 or bg[2] > width-1 or bg[3] > height-1:
                continue
            overlap = np.minimum(blockers[:,2:], bg[2:]) - np.maximum(blockers[:,:2], bg[:2])
            if np.any((overlap >= 0).all(axis=1)):
                continue
            objects.append(box)
            neighbours.append(bg)
            labels.append(label)
            break
    return np.array(objects), np.array(neighbours), labels


def features(backbone, images, boxes):
    h, w = images[0].shape[:2]
    assert all(im.shape == images[0].shape for im in images)
    pixels = np.stack([cv2.resize(im, (640,640))[:,:,::-1] for im in images]).astype(np.float32)
    pixels -= np.array([123.675,116.28,103.53], np.float32)
    pixels /= np.array([58.395,57.12,57.375], np.float32)
    x = torch.from_numpy(pixels).cuda().permute(0,3,1,2).contiguous()
    scaled = torch.as_tensor(boxes * np.array([640/w,640/h]*2, np.float32), device='cuda')
    margins = []
    for fmap in backbone.forward_features(x):
        pooled = roi_align(fmap.float(), [scaled]*len(images), (3,3), 1/16, 2, aligned=True)
        pooled = torch.nn.functional.normalize(pooled.mean((2,3)), dim=1)
        fg, bg = pooled.reshape(len(images),len(boxes),-1).chunk(2, dim=1)
        margins.append(((fg[0] * fg).sum(-1) - (fg[0] * bg).sum(-1)).cpu().numpy())
    return np.stack(margins, axis=-1)


@torch.no_grad()
def main():
    cv2.setNumThreads(1)
    init_default_scope('mmdet')
    cfg = Config.fromfile(str(GIFT / 'configs/gift/gift_dinov2_dinohead_bs1x4_dwd.py'))
    backbone = MODELS.build(cfg.model.backbone)
    weights = torch.load(str(GIFT / 'weights/gift_detr_dwd.pth'), map_location='cpu')['state_dict']
    backbone.load_state_dict({k[9:]:v for k,v in weights.items() if k.startswith('backbone.')}, strict=True)
    del weights
    backbone.cuda().eval()
    learned = [(m, m.alpha.clone(), m.beta.clone()) for m in backbone.modules()
               if isinstance(m, ResidualGIFTInjectedLinear)]
    assert len(learned) == 32
    with (ROOT / 'work_dirs/size_gift/gift_clean.pkl').open('rb') as f:
        d = pickle.load(f)
    rng = np.random.default_rng(20261129)
    selected = sorted(rng.choice(len(d['paths']), 256, replace=False))
    rows = []
    for i in selected:
        clean = Path(d['paths'][i])
        if not clean.is_absolute():
            clean = ROOT / clean
        views = [cv2.imread(str(clean.parents[3] / view / 'VOC2007/JPEGImages' / clean.name)) for view in VIEWS]
        height, width = views[0].shape[:2]
        fg, bg, labels = pair_boxes(d['results'][i][1], width, height, rng)
        if not len(labels):
            continue
        boxes = np.concatenate((fg, bg))
        both = []
        for amount in (0, 1):
            for mod, alpha, beta in learned:
                mod.alpha.copy_(amount * alpha)
                mod.beta.copy_(amount * beta)
            both.append(features(backbone, views, boxes))
        assert np.max(np.abs(both[1][:,:,0] - both[0][:,:,0])) < 2e-5
        for j, (box, label) in enumerate(zip(fg,labels)):
            size = np.sqrt(np.prod(box[2:] - box[:2] + 1))
            for k, view in enumerate(VIEWS):
                for l, layer in enumerate(backbone.out_indices):
                    rows.append((clean.stem, j, d['classes'][label], float(size), view, layer,
                                 float(both[0][k,j,l]), float(both[1][k,j,l])))
    with (OUT / 'margins.csv').open('w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(('image','pair','class','size','view','layer','adapter_off','gift'))
        writer.writerows(rows)
    print('Sampled images:', len(selected), 'eligible images:', len(set(row[0] for row in rows)),
          'pairs:', len(rows)//(len(VIEWS)*4), flush=True)


if __name__ == '__main__':
    main()
