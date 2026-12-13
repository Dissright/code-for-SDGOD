"""Layer-wise linear probe on uniform pseudo corruptions (no huge npz).

Train a source-only logistic classifier on frozen DINOv2 RoI features, then
evaluate on the same 1000 source-test images under each pseudo_val condition.
Answers: does depth↔stability still hold when every object sees the same
corruption (no distance confound)?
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
PSEUDO = [
    'clean', 'fog_heavy', 'darken', 'rain_heavy', 'pixelate', 'defocus',
    'jpeg', 'color_cast', 'low_contrast', 'overexpose', 'shadow', 'sun_flare',
]


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--config',
                   default='configs/cauvis/dinov2_freeze_dinohead_bs2x8_sdgod.py')
    p.add_argument('--checkpoint',
                   default='work_dirs/baseline_12ep/epoch_12.pth')
    p.add_argument('--data-root', default='data')
    p.add_argument('--pseudo-root', default='work_dirs/pseudo_val')
    p.add_argument('--layers', type=int, nargs='+', default=[7, 11, 15, 23])
    p.add_argument('--scale', type=int, default=640)
    p.add_argument('--train-images', type=int, default=1500)
    p.add_argument('--eval-images', type=int, default=500)
    p.add_argument('--max-boxes', type=int, default=20)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--out', default='work_dirs/probe_pseudo_layers.txt')
    return p.parse_args()


def read_boxes(xml_path):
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
        out.append(pooled.mean((2, 3)).float().cpu().numpy())
    return np.stack(out, 1)  # boxes x layers x C


def collect_real_train(args, backbone, rng):
    root = osp.join(args.data_root, 'daytime_sunny', 'VOC2007')
    with open(osp.join(root, 'ImageSets/Main', 'train.txt')) as f:
        ids = [x.strip() for x in f if x.strip()]
    ids = rng.choice(ids, min(args.train_images, len(ids)), replace=False)
    feats, labels, sizes = [], [], []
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
        feats.append(extract(backbone, img, boxes, args.scale, args.layers))
        labels.append(np.concatenate([lab, np.full(len(bg), BG)]))
        sizes.append(np.sqrt((boxes[:, 2] - boxes[:, 0]) *
                             (boxes[:, 3] - boxes[:, 1])))
    print(f'  source_train: {len(ids)} images, {sum(map(len, labels))} boxes',
          flush=True)
    return np.concatenate(feats), np.concatenate(labels), np.concatenate(sizes)


def collect_pseudo(args, backbone, cond, ids, rng):
    root = osp.join(args.pseudo_root, cond, 'VOC2007')
    # annotations are shared/symlinked from clean
    ann_root = osp.join(args.pseudo_root, 'clean', 'VOC2007', 'Annotations')
    if not osp.isdir(ann_root):
        ann_root = osp.join(root, 'Annotations')
    feats, labels, sizes = [], [], []
    for img_id in ids:
        gt, lab = read_boxes(osp.join(ann_root, f'{img_id}.xml'))
        if len(gt) == 0:
            continue
        if len(gt) > args.max_boxes:
            keep = rng.choice(len(gt), args.max_boxes, replace=False)
            gt, lab = gt[keep], lab[keep]
        img = cv2.imread(osp.join(root, 'JPEGImages', f'{img_id}.jpg'))
        if img is None:
            continue
        bg = background_boxes(gt, img.shape[1], img.shape[0], rng)
        boxes = np.concatenate([gt, bg])
        feats.append(extract(backbone, img, boxes, args.scale, args.layers))
        labels.append(np.concatenate([lab, np.full(len(bg), BG)]))
        sizes.append(np.sqrt((boxes[:, 2] - boxes[:, 0]) *
                             (boxes[:, 3] - boxes[:, 1])))
    print(f'  pseudo:{cond}: {len(ids)} images, {sum(map(len, labels))} boxes',
          flush=True)
    return np.concatenate(feats), np.concatenate(labels), np.concatenate(sizes)


def main():
    args = parse_args()
    rng = np.random.default_rng(args.seed)
    init_default_scope('mmdet')
    cfg = Config.fromfile(args.config)
    model = MODELS.build(cfg.model)
    load_checkpoint(model, args.checkpoint, map_location='cpu')
    backbone = model.backbone.cuda().eval()
    backbone.out_indices = args.layers

    xtr, ytr, _ = collect_real_train(args, backbone, rng)

    with open(osp.join(args.pseudo_root, 'clean', 'VOC2007',
                       'ImageSets/Main', 'val.txt')) as f:
        all_ids = [x.strip() for x in f if x.strip()]
    eval_ids = rng.choice(all_ids, min(args.eval_images, len(all_ids)),
                          replace=False)

    data = {}
    for cond in PSEUDO:
        if not osp.isdir(osp.join(args.pseudo_root, cond, 'VOC2007')):
            print(f'  skip missing {cond}', flush=True)
            continue
        data[cond] = collect_pseudo(args, backbone, cond, eval_ids, rng)

    lines = [
        'scale layer condition | per size bin '
        + ', '.join(SIZE_NAMES)
        + ': object accuracy / share predicted background'
    ]
    for li, layer in enumerate(args.layers):
        scaler = StandardScaler().fit(xtr[:, li])
        clf = LogisticRegression(max_iter=1000, C=0.5,
                                 class_weight='balanced', n_jobs=16)
        clf.fit(scaler.transform(xtr[:, li]), ytr)
        for cond, (x, y, size) in data.items():
            pred = clf.predict(scaler.transform(x[:, li]))
            fg = y != BG
            row = [f'{args.scale:>4} L{layer:<2} {("pseudo:"+cond):>18}']
            for lo, hi in SIZE_BINS:
                m = fg & (size >= lo) & (size < hi)
                acc = (pred[m] == y[m]).mean() if m.any() else np.nan
                to_bg = (pred[m] == BG).mean() if m.any() else np.nan
                row.append(f'{100 * acc:5.1f}/{100 * to_bg:4.1f}')
            bg = ~fg
            row.append(f'bg-acc {100 * (pred[bg] == BG).mean():5.1f}')
            lines.append(' '.join(row))
            print(lines[-1], flush=True)

    # retention vs clean for small objects
    lines.append('')
    lines.append('retention vs clean (object acc), bin 32-64:')
    clean_acc = {}
    for li, layer in enumerate(args.layers):
        for cond, (x, y, size) in data.items():
            # recompute from printed logic using stored preds expensive;
            # approximate via re-fit once cached above — redo quickly
            pass
    # dedicated retention block
    for li, layer in enumerate(args.layers):
        scaler = StandardScaler().fit(xtr[:, li])
        clf = LogisticRegression(max_iter=1000, C=0.5,
                                 class_weight='balanced', n_jobs=16)
        clf.fit(scaler.transform(xtr[:, li]), ytr)
        base = None
        for cond, (x, y, size) in data.items():
            pred = clf.predict(scaler.transform(x[:, li]))
            m = (y != BG) & (size >= 32) & (size < 64)
            acc = (pred[m] == y[m]).mean() if m.any() else np.nan
            if cond == 'clean':
                base = acc
                lines.append(f'  L{layer} clean {100 * acc:5.1f}')
            else:
                ret = acc / base if base and base > 0 else np.nan
                lines.append(
                    f'  L{layer} {cond:12s} {100 * acc:5.1f}  ret={ret:.2f}')
                print(lines[-1], flush=True)

    with open(args.out, 'w') as f:
        f.write('\n'.join(lines) + '\n')
    print(f'wrote {args.out}', flush=True)


if __name__ == '__main__':
    main()
