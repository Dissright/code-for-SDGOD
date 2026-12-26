"""Source-only, no optimizer. Measure GIFT's actual rank-six outputs on box/ring pairs."""
import argparse
import pickle
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from mmengine.config import Config
from mmengine.registry import init_default_scope
from mmdet.registry import MODELS

ROOT = Path(__file__).resolve().parents[2]
GIFT = ROOT.parent / 'GIFT'
VIEWS = ('clean', 'low_contrast', 'defocus', 'color_cast')


def masks(ann, width, height):
    boxes = np.concatenate((ann['bboxes'], ann['bboxes_ignore'])) * ([40/width, 40/height] * 2)
    boxes[:, 2:] += [40/width, 40/height]  # inclusive VOC endpoints
    yy, xx = np.indices((40, 40)).reshape(2, -1)

    def overlap(rects):
        x, y, r, b = rects.T[:, :, None]
        return ((np.minimum(xx+1, r)-np.maximum(xx, x)).clip(0) *
                (np.minimum(yy+1, b)-np.maximum(yy, y)).clip(0))

    n = len(ann['labels'])
    inner = overlap(boxes)
    # Exclude any patch touching a different valid/ignored box from the interior.
    occupied = (inner > 0).sum(0)
    fg = inner[:n] * (occupied == 1)
    bg = overlap(boxes[:n]+[-2, -2, 2, 2]) * (occupied == 0)
    keep = (fg.sum(1) >= 1) & (bg.sum(1) >= 1)
    m = np.stack([fg[keep], bg[keep]])
    return torch.tensor(m / m.sum(-1, keepdims=True), dtype=torch.float32), np.flatnonzero(keep)


def instrument(layer, buf, gen):
    w = rot = layer.weight
    vectors = F.normalize(layer.hra_u, dim=1)
    for u in vectors:
        v = u[:, None]
        rot = rot - 2*v @ (v.T @ rot)
    update = layer.alpha*(layer.gate[:, None]*(rot-w))
    scale = layer.beta*(layer.diag_scale[:, None]*w)
    full = w + update + scale
    # Isometric coordinates of the gated rotation, excluding the independent scale.
    basis = torch.linalg.qr(layer.gate[:, None]*vectors.T).Q
    small = basis.T @ update
    err = (basis @ small - update).norm()/update.norm()
    assert err < 1e-4, err
    rand = torch.linalg.qr(torch.randn(len(w), len(vectors), generator=gen).to(w)).Q.T @ w

    def forward(x):
        assert x.shape == (1, 1601, 1024)
        pooled = buf['mask'] @ x[0, 1:]
        for name, weight in [('base', w), ('rot', small), ('random', rand), ('diag', scale)]:
            buf[name].append(F.linear(pooled, weight))
        return F.linear(x, full, layer.bias)
    layer.forward = forward
    return err.item()


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--shard', type=int, default=0)
    parser.add_argument('--shards', type=int, default=1)
    parser.add_argument('--count', type=int, default=64)
    parser.add_argument('--device', choices=['cpu', 'cuda'], default='cpu')
    args = parser.parse_args()
    assert 0 <= args.shard < args.shards and 0 < args.count <= 996
    out = ROOT/'work_dirs/gift_contrast'
    out.mkdir(exist_ok=True)
    with (ROOT/'work_dirs/size_gift/gift_clean.pkl').open('rb') as f:
        dump = pickle.load(f)
    items = sorted(zip(dump['paths'], dump['results']), key=lambda t: Path(t[0]).name)
    assert len(items) == 996
    ids = np.random.default_rng(7281).permutation(len(items))[:args.count]
    cv2.setNumThreads(1)
    init_default_scope('mmdet')
    cfg = Config.fromfile(str(GIFT/'configs/gift/gift_dinov2_dinohead_bs1x4_dwd.py'))
    model = MODELS.build(cfg.model)
    model.load_state_dict(torch.load(GIFT/'weights/gift_detr_dwd.pth', map_location='cpu')['state_dict'], strict=True)
    model.eval().to(args.device)
    buf = {}
    gen = torch.Generator().manual_seed(723)
    errors = [instrument(getattr(b.attn, name), buf, gen)
              for b in model.backbone.blocks[8:] for name in ('qkv', 'proj')]
    print('max reconstruction error', max(errors), flush=True)
    start = time.monotonic()
    for j in range(args.shard, args.count, args.shards):
        i = ids[j]
        dest = out/f'img_{j:04d}.npz'
        if dest.exists():
            continue
        path, (_, ann, _) = items[i]
        path = Path(path)
        assert path.parents[2].name == 'clean'
        keys = ('base', 'rot', 'random', 'diag')
        views = {k: [] for k in keys}
        for t, name in enumerate(VIEWS):
            im = cv2.imread(str(path.parents[3]/name/'VOC2007/JPEGImages'/path.name))
            if not t:
                h, w = im.shape[:2]
                buf['mask'], gt = masks(ann, w, h)
                buf['mask'] = buf['mask'].to(args.device)
                if not len(gt):
                    break
            assert im.shape[:2] == (h, w)
            x = torch.from_numpy(cv2.resize(im, (640, 640))).permute(2, 0, 1).contiguous()
            inp = model.data_preprocessor(dict(inputs=[x]), False)['inputs']
            buf.update({k: [] for k in keys})
            model.backbone.forward_features(inp)
            for k in keys:
                assert len(buf[k]) == 32
                views[k].append(buf[k])
        data = dict(idx=i, gt=gt, labels=ann['labels'][gt], total=len(ann['labels']), views=VIEWS)
        if len(gt):
            for k in keys:
                # [projection, view, inner/ring, instance, channel]
                metrics = []
                coords = []
                for p in range(32):
                    z = torch.stack([v[p] for v in views[k]])
                    if k == 'rot':
                        coords.append(z)
                    a, b = z.unbind(1)
                    d = a-b
                    terms = [d[0].expand_as(d), d, a-a[0], b-b[0], d-d[0]]
                    metrics.append(torch.stack([u.square().sum(-1) for u in terms], -1))
                data[k] = torch.stack(metrics).cpu().numpy()
                if coords:
                    data['coords'] = torch.stack(coords).cpu().numpy()
                assert np.isfinite(data[k]).all()
        tmp = dest.with_suffix('.tmp.npz')
        np.savez(tmp, **data)
        tmp.replace(dest)
        print(j, i, len(gt), round(time.monotonic()-start, 1), flush=True)


if __name__ == '__main__':
    main()
