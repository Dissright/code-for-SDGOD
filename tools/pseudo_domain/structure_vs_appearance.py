"""Paired stability: shallow appearance vs de-styled structure vs deep semantics.

For the same source-test images and GT boxes under clean vs corruptions, compare:
1) raw RoI feature cosine (appearance)
2) channel-InstanceNorm then RoI cosine (style-removed / structure proxy)
3) image-patch edge-histogram cosine (pure spatial structure, no network)

If the hypothesis holds: IN(L7) and edges stay more stable than raw L7 under
uniform corruptions; L23 raw is already stable.
"""
import argparse
import os.path as osp
import xml.etree.ElementTree as ET

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from mmengine.config import Config
from mmengine.registry import init_default_scope
from mmengine.runner import load_checkpoint
from torchvision.ops import roi_align

from mmdet.registry import MODELS

CLASSES = ('bus', 'bike', 'car', 'motor', 'person', 'rider', 'truck')
MEAN = np.array([123.675, 116.28, 103.53], np.float32)
STD = np.array([58.395, 57.12, 57.375], np.float32)
CONDS = ['fog_heavy', 'darken', 'rain_heavy', 'pixelate', 'defocus', 'jpeg']
SIZE_BINS = [(32, 64), (64, 128), (128, 1e5)]


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--config',
                   default='configs/cauvis/dinov2_freeze_dinohead_bs2x8_sdgod.py')
    p.add_argument('--checkpoint',
                   default='work_dirs/baseline_12ep/epoch_12.pth')
    p.add_argument('--pseudo-root', default='work_dirs/pseudo_val')
    p.add_argument('--layers', type=int, nargs='+', default=[7, 11, 23])
    p.add_argument('--scale', type=int, default=640)
    p.add_argument('--num-images', type=int, default=400)
    p.add_argument('--max-boxes', type=int, default=15)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--out', default='work_dirs/structure_vs_appearance.txt')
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


def edge_hist(img_bgr, boxes, bins=18):
    """Per-box orientation histogram of Sobel edges (structure only)."""
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    mag = np.sqrt(gx * gx + gy * gy)
    ang = (np.arctan2(gy, gx) + np.pi) / (2 * np.pi)  # [0,1)
    hists = []
    H, W = gray.shape
    for x1, y1, x2, y2 in boxes:
        xa, ya = int(max(x1, 0)), int(max(y1, 0))
        xb, yb = int(min(x2, W)), int(min(y2, H))
        if xb <= xa + 2 or yb <= ya + 2:
            hists.append(np.zeros(bins, np.float32))
            continue
        m = mag[ya:yb, xa:xb].ravel()
        a = ang[ya:yb, xa:xb].ravel()
        w = m > np.percentile(m, 50) if m.size else np.zeros(0, bool)
        if not np.any(w):
            hists.append(np.zeros(bins, np.float32))
            continue
        hist, _ = np.histogram(a[w], bins=bins, range=(0, 1),
                               weights=m[w], density=True)
        hists.append(hist.astype(np.float32))
    return np.stack(hists)


def cos_rows(a, b, eps=1e-8):
    a = a.astype(np.float32)
    b = b.astype(np.float32)
    na = np.linalg.norm(a, axis=1, keepdims=True).clip(eps)
    nb = np.linalg.norm(b, axis=1, keepdims=True).clip(eps)
    return ((a / na) * (b / nb)).sum(1)


@torch.no_grad()
def extract_raw_and_in(backbone, img_bgr, boxes, scale, layers):
    """Return dict layer -> (raw_roi[N,C], in_roi[N,C])."""
    h, w = img_bgr.shape[:2]
    x = cv2.resize(img_bgr, (scale, scale))[:, :, ::-1].astype(np.float32)
    x = torch.from_numpy((x - MEAN) / STD).permute(2, 0, 1)[None].cuda()
    feats = backbone.forward_features(x)
    sb = boxes.copy()
    sb[:, [0, 2]] *= scale / w
    sb[:, [1, 3]] *= scale / h
    rois = torch.cat([torch.zeros(len(sb), 1), torch.from_numpy(sb)], 1).cuda()
    out = {}
    for layer, f in zip(layers, feats):
        # raw
        raw = roi_align(f.float(), rois, output_size=(3, 3),
                        spatial_scale=1 / backbone.patch_size,
                        sampling_ratio=2, aligned=True)
        raw_v = raw.mean((2, 3))
        # instance-norm over spatial tokens then pool (de-style)
        # f: 1 x C x Ht x Wt
        mu = f.float().mean(dim=(2, 3), keepdim=True)
        std = f.float().std(dim=(2, 3), keepdim=True).clamp_min(1e-5)
        fin = (f.float() - mu) / std
        inn = roi_align(fin, rois, output_size=(3, 3),
                        spatial_scale=1 / backbone.patch_size,
                        sampling_ratio=2, aligned=True)
        in_v = inn.mean((2, 3))
        out[layer] = (raw_v.cpu().numpy(), in_v.cpu().numpy())
    return out


def main():
    args = parse_args()
    rng = np.random.default_rng(args.seed)
    init_default_scope('mmdet')
    cfg = Config.fromfile(args.config)
    model = MODELS.build(cfg.model)
    load_checkpoint(model, args.checkpoint, map_location='cpu')
    backbone = model.backbone.cuda().eval()
    backbone.out_indices = args.layers

    clean_root = osp.join(args.pseudo_root, 'clean', 'VOC2007')
    with open(osp.join(clean_root, 'ImageSets/Main', 'val.txt')) as f:
        ids = [x.strip() for x in f if x.strip()]
    ids = list(rng.choice(ids, min(args.num_images, len(ids)), replace=False))

    # accumulators: cond -> layer -> mode -> list of cosines + sizes
    modes = ['raw', 'IN', 'edge']
    store = {c: {L: {m: [] for m in modes} for L in args.layers}
             for c in CONDS}
    store_size = {c: [] for c in CONDS}
    edge_store = {c: [] for c in CONDS}

    for i, img_id in enumerate(ids):
        gt, _ = read_boxes(osp.join(clean_root, 'Annotations', f'{img_id}.xml'))
        if len(gt) == 0:
            continue
        if len(gt) > args.max_boxes:
            keep = rng.choice(len(gt), args.max_boxes, replace=False)
            gt = gt[keep]
        clean = cv2.imread(osp.join(clean_root, 'JPEGImages', f'{img_id}.jpg'))
        if clean is None:
            continue
        clean_f = extract_raw_and_in(backbone, clean, gt, args.scale,
                                     args.layers)
        clean_e = edge_hist(clean, gt)
        sizes = np.sqrt((gt[:, 2] - gt[:, 0]) * (gt[:, 3] - gt[:, 1]))

        for cond in CONDS:
            path = osp.join(args.pseudo_root, cond, 'VOC2007', 'JPEGImages',
                            f'{img_id}.jpg')
            img = cv2.imread(path)
            if img is None:
                continue
            corrupt_f = extract_raw_and_in(backbone, img, gt, args.scale,
                                           args.layers)
            corrupt_e = edge_hist(img, gt)
            for L in args.layers:
                cr, ci = clean_f[L]
                xr, xi = corrupt_f[L]
                store[cond][L]['raw'].append(cos_rows(cr, xr))
                store[cond][L]['IN'].append(cos_rows(ci, xi))
            edge_store[cond].append(cos_rows(clean_e, corrupt_e))
            store_size[cond].append(sizes)
        if (i + 1) % 50 == 0:
            print(f'  {i + 1}/{len(ids)}', flush=True)

    lines = [
        'Paired cosine similarity (clean vs corruption), higher = more stable',
        'raw = appearance; IN = channel instance-norm then RoI (de-style); '
        'edge = Sobel orientation hist in box',
        '',
    ]
    for cond in CONDS:
        if not store_size[cond]:
            continue
        sizes = np.concatenate(store_size[cond])
        edges = np.concatenate(edge_store[cond])
        lines.append(f'== {cond}  (n_boxes={len(sizes)}) ==')
        for lo, hi in SIZE_BINS:
            m = (sizes >= lo) & (sizes < hi)
            if not m.any():
                continue
            e = float(edges[m].mean())
            lines.append(f'  size [{lo},{hi})  edge_cos={e:.3f}')
            for L in args.layers:
                raw = np.concatenate(store[cond][L]['raw'])
                inn = np.concatenate(store[cond][L]['IN'])
                lines.append(
                    f'    L{L}: raw={raw[m].mean():.3f}  IN={inn[m].mean():.3f}'
                    f'  (IN-raw={inn[m].mean() - raw[m].mean():+.3f})')
        # overall
        lines.append('  ALL sizes:')
        lines.append(f'    edge_cos={edges.mean():.3f}')
        for L in args.layers:
            raw = np.concatenate(store[cond][L]['raw'])
            inn = np.concatenate(store[cond][L]['IN'])
            lines.append(
                f'    L{L}: raw={raw.mean():.3f}  IN={inn.mean():.3f}'
                f'  (IN-raw={inn.mean() - raw.mean():+.3f})')
        lines.append('')
        print('\n'.join(lines[-12:]), flush=True)

    # summary table for small objects
    lines.append('SUMMARY size [32,64): mean cosine')
    hdr = f'{"cond":12s}  edge   ' + '  '.join(
        [f'L{L}raw L{L}IN' for L in args.layers])
    lines.append(hdr)
    for cond in CONDS:
        if not store_size[cond]:
            continue
        sizes = np.concatenate(store_size[cond])
        edges = np.concatenate(edge_store[cond])
        m = (sizes >= 32) & (sizes < 64)
        cells = [f'{cond:12s}', f'{edges[m].mean():.3f}']
        for L in args.layers:
            raw = np.concatenate(store[cond][L]['raw'])
            inn = np.concatenate(store[cond][L]['IN'])
            cells.append(f'{raw[m].mean():.3f}')
            cells.append(f'{inn[m].mean():.3f}')
        lines.append('  '.join(cells))

    with open(args.out, 'w') as f:
        f.write('\n'.join(lines) + '\n')
    print(f'wrote {args.out}', flush=True)


if __name__ == '__main__':
    main()
