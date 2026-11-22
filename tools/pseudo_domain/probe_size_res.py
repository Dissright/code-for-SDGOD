"""Does the frozen backbone still carry small objects under shift?

The detector-level test cannot separate the backbone from the head: raising
the test resolution moves every object out of the scale range the head was
trained on. This probe skips the head. For ground-truth boxes, plus
background boxes of matched size, it RoI-pools frozen DINOv2 tokens at two
input resolutions and several depths, fits a linear classifier (7 classes +
background) on the source only, and reports per target domain and object
size how often objects are recognised and how often they are taken for
background.
"""
import argparse
import os.path as osp
import xml.etree.ElementTree as ET

import cv2
import numpy as np
import torch
from mmengine.config import Config
from mmengine.registry import init_default_scope
from mmengine.runner import load_checkpoint
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from torchvision.ops import box_iou, roi_align

from mmdet.registry import MODELS

CLASSES = ('bus', 'bike', 'car', 'motor', 'person', 'rider', 'truck')
BG = len(CLASSES)
MEAN = np.array([123.675, 116.28, 103.53], np.float32)
STD = np.array([58.395, 57.12, 57.375], np.float32)
SIZE_BINS = [(32, 64), (64, 128), (128, 1e5)]
SIZE_NAMES = ['32-64', '64-128', '>128']
SPLITS = {
    'source_train': ('daytime_sunny', 'train.txt'),
    'source_test': ('daytime_sunny', 'test.txt'),
    'daytime_foggy': ('daytime_foggy', 'train.txt'),
    'dusk_rainy': ('dusk_rainy', 'train.txt'),
    'night_rainy': ('night_rainy', 'train.txt'),
    'Night-Sunny': ('Night-Sunny', 'train.txt'),
}


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--config',
                   default='configs/cauvis/dinov2_freeze_dinohead_bs2x8_sdgod.py')
    p.add_argument('--checkpoint',
                   default='work_dirs/baseline_12ep/epoch_12.pth')
    p.add_argument('--data-root', default='data')
    p.add_argument('--layers', type=int, nargs='+',
                   default=[3, 7, 11, 15, 19, 23])
    p.add_argument('--scales', type=int, nargs='+', default=[640, 960])
    p.add_argument('--train-images', type=int, default=1500)
    p.add_argument('--eval-images', type=int, default=500)
    p.add_argument('--max-boxes', type=int, default=20)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--out', default='work_dirs/probe_size_res')
    return p.parse_args()


def read_boxes(xml_path):
    """Boxes the benchmark evaluates: not difficult, both sides >= 32 px."""
    boxes, labels = [], []
    for obj in ET.parse(xml_path).getroot().findall('object'):
        name = obj.find('name').text
        if name not in CLASSES:
            continue
        diff = obj.find('difficult')
        if diff is not None and int(diff.text) == 1:
            continue
        bb = obj.find('bndbox')
        x1, y1, x2, y2 = (float(bb.find(k).text)
                          for k in ('xmin', 'ymin', 'xmax', 'ymax'))
        if x2 - x1 < 32 or y2 - y1 < 32:
            continue
        boxes.append([x1, y1, x2, y2])
        labels.append(CLASSES.index(name))
    return np.array(boxes, np.float32).reshape(-1, 4), np.array(labels)


def background_boxes(gt, w, h, rng, tries=50):
    """One background box per object, same size, IoU < 0.1 with every box."""
    out = []
    gt_t = torch.from_numpy(gt)
    for x1, y1, x2, y2 in gt:
        bw, bh = x2 - x1, y2 - y1
        for _ in range(tries):
            nx = rng.uniform(0, max(w - bw, 1))
            ny = rng.uniform(0, max(h - bh, 1))
            cand = torch.tensor([[nx, ny, nx + bw, ny + bh]])
            if box_iou(cand, gt_t).max() < 0.1:
                out.append(cand[0].numpy())
                break
    return np.array(out, np.float32).reshape(-1, 4)


@torch.no_grad()
def extract(backbone, img_bgr, boxes, scale, layers):
    h, w = img_bgr.shape[:2]
    x = cv2.resize(img_bgr, (scale, scale))[:, :, ::-1].astype(np.float32)
    x = torch.from_numpy((x - MEAN) / STD).permute(2, 0, 1)[None].cuda()
    feats = backbone.forward_features(x)
    sb = boxes.copy()
    sb[:, [0, 2]] *= scale / w
    sb[:, [1, 3]] *= scale / h
    rois = torch.cat([torch.zeros(len(sb), 1), torch.from_numpy(sb)], 1).cuda()
    out = []
    for f in feats:
        pooled = roi_align(f.float(), rois, output_size=(3, 3),
                           spatial_scale=1 / backbone.patch_size,
                           sampling_ratio=2, aligned=True)
        out.append(pooled.mean((2, 3)).half().cpu().numpy())
    return np.stack(out, 1)                      # boxes x layers x C


def collect(args, backbone, split, n_images, rng):
    domain, list_name = SPLITS[split]
    root = osp.join(args.data_root, domain, 'VOC2007')
    with open(osp.join(root, 'ImageSets/Main', list_name)) as f:
        ids = [x.strip() for x in f if x.strip()]
    ids = rng.choice(ids, min(n_images, len(ids)), replace=False)
    feats = {s: [] for s in args.scales}
    labels, sizes = [], []
    for img_id in ids:
        gt, lab = read_boxes(osp.join(root, 'Annotations', f'{img_id}.xml'))
        if len(gt) == 0:
            continue
        if len(gt) > args.max_boxes:
            keep = rng.choice(len(gt), args.max_boxes, replace=False)
            gt, lab = gt[keep], lab[keep]
        img = cv2.imread(osp.join(root, 'JPEGImages', f'{img_id}.jpg'))
        bg = background_boxes(gt, img.shape[1], img.shape[0], rng)
        boxes = np.concatenate([gt, bg])
        for s in args.scales:
            feats[s].append(extract(backbone, img, boxes, s, args.layers))
        labels.append(np.concatenate([lab, np.full(len(bg), BG)]))
        sizes.append(np.sqrt((boxes[:, 2] - boxes[:, 0]) *
                             (boxes[:, 3] - boxes[:, 1])))
    print(f'  {split}: {len(ids)} images, {sum(map(len, labels))} boxes',
          flush=True)
    return ({s: np.concatenate(v) for s, v in feats.items()},
            np.concatenate(labels), np.concatenate(sizes))


def main():
    args = parse_args()
    rng = np.random.default_rng(args.seed)
    init_default_scope('mmdet')
    cfg = Config.fromfile(args.config)
    model = MODELS.build(cfg.model)
    load_checkpoint(model, args.checkpoint, map_location='cpu')
    backbone = model.backbone.cuda().eval()
    backbone.out_indices = args.layers

    data = {}
    for split in SPLITS:
        n = args.train_images if split == 'source_train' else args.eval_images
        data[split] = collect(args, backbone, split, n, rng)
    np.savez_compressed(
        f'{args.out}.npz',
        **{f'{sp}__{s}': v[0][s] for sp, v in data.items() for s in args.scales},
        **{f'{sp}__labels': v[1] for sp, v in data.items()},
        **{f'{sp}__sizes': v[2] for sp, v in data.items()})

    evals = [k for k in SPLITS if k != 'source_train']
    lines = []
    for s in args.scales:
        for li, layer in enumerate(args.layers):
            xtr = data['source_train'][0][s][:, li].astype(np.float32)
            ytr = data['source_train'][1]
            scaler = StandardScaler().fit(xtr)
            clf = LogisticRegression(max_iter=1000, C=0.5,
                                     class_weight='balanced', n_jobs=16)
            clf.fit(scaler.transform(xtr), ytr)
            for split in evals:
                x, y, size = data[split]
                pred = clf.predict(scaler.transform(
                    x[s][:, li].astype(np.float32)))
                fg = y != BG
                row = [f'{s:>4} L{layer:<2} {split:>13}']
                for lo, hi in SIZE_BINS:
                    m = fg & (size >= lo) & (size < hi)
                    acc = (pred[m] == y[m]).mean() if m.any() else np.nan
                    to_bg = (pred[m] == BG).mean() if m.any() else np.nan
                    row.append(f'{100 * acc:5.1f}/{100 * to_bg:4.1f}')
                bg = ~fg
                row.append(f'bg-acc {100 * (pred[bg] == BG).mean():5.1f}')
                lines.append(' '.join(row))
                print(lines[-1], flush=True)

    header = ('scale layer domain | per size bin ' + ', '.join(SIZE_NAMES)
              + ': object accuracy / share predicted background')
    with open(f'{args.out}.txt', 'w') as f:
        f.write(header + '\n' + '\n'.join(lines) + '\n')


if __name__ == '__main__':
    main()
