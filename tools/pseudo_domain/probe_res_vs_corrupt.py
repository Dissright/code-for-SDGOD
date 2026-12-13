"""Discriminate: insufficient resolution vs irreversible pixel wipeout.

Same source-test images under clean / fog_heavy / darken / rain_heavy.
Frozen DINOv2 RoI linear probe at input scales 640 / 960 / 1280.
Focus: object accuracy for original-size bin [32, 64).

Judgement (bin 32-64, deep layer preferred):
  - corrupt accuracy rises clearly with scale toward clean → resolution-limited
  - scale helps clean but not corrupt (or barely) → pixels already wiped
No npz written.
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
CONDS = ['clean', 'fog_heavy', 'darken', 'rain_heavy']


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--config',
                   default='configs/cauvis/dinov2_freeze_dinohead_bs2x8_sdgod.py')
    p.add_argument('--checkpoint',
                   default='work_dirs/baseline_12ep/epoch_12.pth')
    p.add_argument('--data-root', default='data')
    p.add_argument('--pseudo-root', default='work_dirs/pseudo_val')
    p.add_argument('--layers', type=int, nargs='+', default=[7, 11, 23])
    p.add_argument('--scales', type=int, nargs='+', default=[640, 960, 1280])
    p.add_argument('--train-images', type=int, default=1200)
    p.add_argument('--eval-images', type=int, default=400)
    p.add_argument('--max-boxes', type=int, default=20)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--out', default='work_dirs/probe_res_vs_corrupt.txt')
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
def extract(backbone, img_bgr, boxes, scale):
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
    return np.stack(out, 1)  # N x L x C


def collect_train(args, backbone, scale, rng):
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
        feats.append(extract(backbone, img, boxes, scale))
        labels.append(np.concatenate([lab, np.full(len(bg), BG)]))
        sizes.append(np.sqrt((boxes[:, 2] - boxes[:, 0]) *
                             (boxes[:, 3] - boxes[:, 1])))
    print(f'  train@{scale}: {len(ids)} imgs, {sum(map(len, labels))} boxes',
          flush=True)
    return (np.concatenate(feats), np.concatenate(labels),
            np.concatenate(sizes))


def collect_cond(args, backbone, cond, ids, scale, rng):
    root = osp.join(args.pseudo_root, cond, 'VOC2007')
    ann = osp.join(args.pseudo_root, 'clean', 'VOC2007', 'Annotations')
    feats, labels, sizes = [], [], []
    for img_id in ids:
        gt, lab = read_boxes(osp.join(ann, f'{img_id}.xml'))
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
        feats.append(extract(backbone, img, boxes, scale))
        labels.append(np.concatenate([lab, np.full(len(bg), BG)]))
        sizes.append(np.sqrt((boxes[:, 2] - boxes[:, 0]) *
                             (boxes[:, 3] - boxes[:, 1])))
    print(f'  {cond}@{scale}: {sum(map(len, labels))} boxes', flush=True)
    return (np.concatenate(feats), np.concatenate(labels),
            np.concatenate(sizes))


def acc_to_bg(pred, y, size, lo, hi):
    m = (y != BG) & (size >= lo) & (size < hi)
    if not m.any():
        return np.nan, np.nan, 0
    return ((pred[m] == y[m]).mean(),
            (pred[m] == BG).mean(),
            int(m.sum()))


def main():
    args = parse_args()
    rng = np.random.default_rng(args.seed)
    init_default_scope('mmdet')
    cfg = Config.fromfile(args.config)
    model = MODELS.build(cfg.model)
    load_checkpoint(model, args.checkpoint, map_location='cpu')
    backbone = model.backbone.cuda().eval()
    backbone.out_indices = args.layers

    with open(osp.join(args.pseudo_root, 'clean', 'VOC2007',
                       'ImageSets/Main', 'val.txt')) as f:
        all_ids = [x.strip() for x in f if x.strip()]
    eval_ids = list(rng.choice(all_ids, min(args.eval_images, len(all_ids)),
                               replace=False))

    lines = [
        'Resolution vs corruption probe (frozen DINOv2 RoI linear clf)',
        f'layers={args.layers} scales={args.scales}',
        f'train_images={args.train_images} eval_images={args.eval_images}',
        'Per-scale classifier trained on real daytime_sunny train only.',
        'Eval on paired pseudo_val IDs. Size = sqrt(area) on original image.',
        '',
        'format: scale layer cond | bin:acc/to_bg(n) ...',
        '',
    ]

    # results[scale][layer][cond][bin_name] = (acc, to_bg, n)
    results = {}

    for scale in args.scales:
        print(f'=== scale {scale} ===', flush=True)
        try:
            xtr, ytr, _ = collect_train(args, backbone, scale, rng)
        except RuntimeError as e:
            print(f'OOM/fail train@{scale}: {e}', flush=True)
            torch.cuda.empty_cache()
            lines.append(f'SKIP scale {scale}: {e}')
            continue

        cond_data = {}
        for cond in CONDS:
            try:
                cond_data[cond] = collect_cond(
                    args, backbone, cond, eval_ids, scale, rng)
            except RuntimeError as e:
                print(f'OOM/fail {cond}@{scale}: {e}', flush=True)
                torch.cuda.empty_cache()
                cond_data[cond] = None

        results[scale] = {}
        for li, layer in enumerate(args.layers):
            scaler = StandardScaler().fit(xtr[:, li])
            clf = LogisticRegression(max_iter=1000, C=0.5,
                                     class_weight='balanced', n_jobs=16)
            clf.fit(scaler.transform(xtr[:, li]), ytr)
            results[scale][layer] = {}
            for cond in CONDS:
                if cond_data[cond] is None:
                    continue
                x, y, size = cond_data[cond]
                pred = clf.predict(scaler.transform(x[:, li]))
                results[scale][layer][cond] = {}
                parts = [f'{scale:>4} L{layer:<2} {cond:11s}']
                for lo, hi in SIZE_BINS:
                    acc, tbg, n = acc_to_bg(pred, y, size, lo, hi)
                    results[scale][layer][cond][(lo, hi)] = (acc, tbg, n)
                    parts.append(f'[{lo}-{hi}):{100*acc:5.1f}/{100*tbg:4.1f}(n={n})')
                line = ' '.join(parts)
                lines.append(line)
                print(line, flush=True)
        torch.cuda.empty_cache()

    # ===== judgement tables for bin 32-64 =====
    lines.append('')
    lines.append('========== FOCUS: size [32,64) object accuracy (%) ==========')
    for layer in args.layers:
        lines.append(f'--- L{layer} ---')
        hdr = f'{"cond":11s}' + ''.join(f'{s:>8d}' for s in args.scales
                                         if s in results)
        lines.append(hdr)
        for cond in CONDS:
            row = [f'{cond:11s}']
            for s in args.scales:
                if s not in results or layer not in results[s]:
                    row.append(f'{"":>8s}')
                    continue
                if cond not in results[s][layer]:
                    row.append(f'{"NA":>8s}')
                    continue
                acc, _, n = results[s][layer][cond][(32, 64)]
                row.append(f'{100*acc:7.1f}')
            lines.append(''.join(row))
        # deltas vs 640 and retention vs clean
        if 640 in results and layer in results[640]:
            lines.append('delta vs 640 (pp):')
            for cond in CONDS:
                if cond not in results[640][layer]:
                    continue
                base = results[640][layer][cond][(32, 64)][0]
                row = [f'{cond:11s}']
                for s in args.scales:
                    if s not in results or cond not in results[s][layer]:
                        row.append(f'{"":>8s}')
                        continue
                    acc = results[s][layer][cond][(32, 64)][0]
                    row.append(f'{100*(acc-base):+7.1f}')
                lines.append(''.join(row))
            lines.append('retention = cond/clean:')
            for cond in CONDS:
                if cond == 'clean':
                    continue
                row = [f'{cond:11s}']
                for s in args.scales:
                    if s not in results or cond not in results[s][layer]:
                        row.append(f'{"":>8s}')
                        continue
                    cacc = results[s][layer]['clean'][(32, 64)][0]
                    acc = results[s][layer][cond][(32, 64)][0]
                    ret = acc / cacc if cacc > 0 else np.nan
                    row.append(f'{ret:7.2f}')
                lines.append(''.join(row))
        lines.append('')

    # auto verdict on L23 (and L7) for fog_heavy + darken
    lines.append('========== AUTO VERDICT ==========')
    for layer in args.layers:
        if 640 not in results or 1280 not in results:
            # try highest available
            scales_ok = [s for s in args.scales if s in results]
            if len(scales_ok) < 2 or layer not in results[scales_ok[0]]:
                continue
            s0, s1 = scales_ok[0], scales_ok[-1]
        else:
            s0, s1 = 640, 1280
        if layer not in results[s0] or layer not in results[s1]:
            continue
        lines.append(f'L{layer}: compare {s0} → {s1} on [32,64)')
        clean_gain = (results[s1][layer]['clean'][(32, 64)][0]
                      - results[s0][layer]['clean'][(32, 64)][0])
        lines.append(f'  clean gain: {100*clean_gain:+.1f} pp')
        votes_res, votes_wipe = 0, 0
        for cond in ['fog_heavy', 'darken', 'rain_heavy']:
            if cond not in results[s0][layer] or cond not in results[s1][layer]:
                continue
            a0 = results[s0][layer][cond][(32, 64)][0]
            a1 = results[s1][layer][cond][(32, 64)][0]
            c0 = results[s0][layer]['clean'][(32, 64)][0]
            c1 = results[s1][layer]['clean'][(32, 64)][0]
            gain = a1 - a0
            # residual gap to clean at high res
            gap1 = c1 - a1
            gap0 = c0 - a0
            lines.append(
                f'  {cond}: {100*a0:.1f} → {100*a1:.1f} '
                f'(gain {100*gain:+.1f} pp); '
                f'gap_to_clean {100*gap0:.1f} → {100*gap1:.1f} pp')
            # resolution helps if gain >= 3pp OR closes >=30% of the gap
            closed = (gap0 - gap1) / gap0 if gap0 > 0.05 else (1.0 if gain > 0.03 else 0.0)
            if gain >= 0.03 or closed >= 0.30:
                votes_res += 1
                lines.append(f'    → leans resolution (closed={closed:.2f})')
            else:
                votes_wipe += 1
                lines.append(f'    → leans wipeout (closed={closed:.2f})')
        if votes_res > votes_wipe:
            verdict = 'RESOLUTION-LIMITED (explanation 1)'
        elif votes_wipe > votes_res:
            verdict = 'PIXEL WIPEOUT (explanation 2)'
        else:
            verdict = 'MIXED / INCONCLUSIVE'
        lines.append(f'  L{layer} verdict: {verdict} '
                     f'(res_votes={votes_res}, wipe_votes={votes_wipe})')
        lines.append('')

    with open(args.out, 'w') as f:
        f.write('\n'.join(lines) + '\n')
    print(f'wrote {args.out}', flush=True)
    print('\n'.join(lines[-40:]), flush=True)


if __name__ == '__main__':
    main()
