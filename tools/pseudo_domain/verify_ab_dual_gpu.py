"""Dual-GPU verification for Exp A/B. No full training.

GPU0 (physical CUDA_VISIBLE map): deeppyr smoke + param/freeze checks
GPU1: sethbs smoke + eval identity + mask coverage check + opt updates
"""
import argparse
import math
import os
import sys
import time

import torch
import torch.nn as nn
from torch.nn.functional import interpolate
from mmengine.config import Config
from mmengine.registry import init_default_scope
from mmengine.structures import InstanceData

from mmdet.registry import MODELS
from mmdet.structures import DetDataSample


def fake_batch(device, bs=2, h=640, w=640, n_box=3, known_box=None):
    imgs = torch.randn(bs, 3, h, w, device=device)
    samples = []
    for i in range(bs):
        ds = DetDataSample()
        ds.set_metainfo(dict(
            img_shape=(h, w), ori_shape=(720, 1280), pad_shape=(h, w),
            batch_input_shape=(h, w), scale_factor=(w / 1280., h / 720.),
            img_id=i, img_path=f'fake_{i}.jpg'))
        gt = InstanceData()
        if known_box is not None and i == 0:
            boxes = known_box.to(device=device, dtype=torch.float32)
        else:
            boxes = torch.tensor(
                [[40 + 30 * j, 50 + 20 * j, 120 + 30 * j, 160 + 20 * j]
                 for j in range(n_box)], dtype=torch.float32, device=device)
        gt.bboxes = boxes
        gt.labels = torch.zeros(boxes.shape[0], dtype=torch.long, device=device)
        ds.gt_instances = gt
        samples.append(ds)
    return imgs, samples


def smoke(cfg_path, device, iters=2, bs=2, tag=''):
    init_default_scope('mmdet')
    cfg = Config.fromfile(cfg_path)
    model = MODELS.build(cfg.model).to(device)
    model.train()
    model.backbone.eval()
    for p in model.backbone.parameters():
        p.requires_grad = False

    # snapshot trainable vs frozen
    bb0 = next(model.backbone.parameters()).detach().clone()
    train_params = [p for p in model.parameters() if p.requires_grad]
    # pick a neck param and optionally hbs
    neck_p = next(model.neck.parameters())
    neck0 = neck_p.detach().clone()
    hbs_p = None
    hbs0 = None
    if hasattr(model, 'hbs'):
        hbs_p = next(model.hbs.parameters())
        hbs0 = hbs_p.detach().clone()

    opt = torch.optim.AdamW(train_params, lr=1e-4)
    torch.cuda.reset_peak_memory_stats(device)
    torch.cuda.synchronize()
    t0 = time.time()
    for i in range(iters):
        imgs, samples = fake_batch(device, bs=bs)
        opt.zero_grad(set_to_none=True)
        losses = model.loss(imgs, samples)
        loss = sum(v for v in losses.values() if torch.is_tensor(v))
        loss.backward()
        opt.step()
        print(f'[{tag}] iter {i} loss={float(loss):.3f} keys={len(losses)}',
              flush=True)
    torch.cuda.synchronize()
    dt = (time.time() - t0) / iters
    peak = torch.cuda.max_memory_allocated(device) / (1024 ** 3)

    bb1 = next(model.backbone.parameters()).detach()
    neck1 = neck_p.detach()
    freeze_ok = torch.equal(bb0, bb1)
    neck_changed = not torch.equal(neck0, neck1)
    hbs_changed = None
    if hbs_p is not None:
        hbs_changed = not torch.equal(hbs0, hbs_p.detach())
    print(f'[{tag}] sec/iter={dt:.2f} peak={peak:.2f}GiB '
          f'backbone_frozen={freeze_ok} neck_updated={neck_changed} '
          f'hbs_updated={hbs_changed}', flush=True)
    return dict(dt=dt, peak=peak, freeze_ok=freeze_ok,
                neck_changed=neck_changed, hbs_changed=hbs_changed,
                model=model, cfg=cfg)


@torch.no_grad()
def eval_identity(model_hbs, device):
    cfg_base = Config.fromfile(
        'configs/cauvis/dinov2_freeze_dinohead_bs2x8_sdgod.py')
    model_base = MODELS.build(cfg_base.model).to(device).eval()
    hbs_sd = model_hbs.state_dict()
    base_sd = model_base.state_dict()
    shared = {k: hbs_sd[k] for k in base_sd
              if k in hbs_sd and base_sd[k].shape == hbs_sd[k].shape}
    model_base.load_state_dict(shared, strict=False)
    model_hbs.eval()
    imgs, samples = fake_batch(device, bs=1)
    out_h = model_hbs.predict(imgs, samples, rescale=False)
    out_b = model_base.predict(imgs, samples, rescale=False)
    b0 = out_b[0].pred_instances.bboxes
    b1 = out_h[0].pred_instances.bboxes
    if hasattr(b0, 'tensor'):
        b0, b1 = b0.tensor, b1.tensor
    s0 = out_b[0].pred_instances.scores
    s1 = out_h[0].pred_instances.scores
    db = (b0 - b1).abs().max().item() if b0.numel() else 0.0
    ds = (s0 - s1).abs().max().item() if s0.numel() else 0.0
    print(f'[sethbs] eval identity max|Δbox|={db:.3e} max|Δscore|={ds:.3e}',
          flush=True)
    return db, ds


@torch.no_grad()
def check_mask_coverage(model, device):
    """Verify GT box lands inside fg mask at each pyramid level.

    Use the same nearest-interpolate of the full-res mask as HBS itself
    (do NOT remap boxes by stride floor/ceil — that mismatches nearest).
    """
    box = torch.tensor([[100., 120., 220., 280.]])
    imgs, samples = fake_batch(device, bs=1, known_box=box)
    mask = model.hbs.build_binary_mask(samples, imgs)
    assert mask[0, 0, 120:280, 100:220].min() == 1
    assert mask[0, 0, 0, 0] == 0
    feats = model.extract_feat(imgs)
    hbs_feats = model.hbs.forward(feats, mask)
    ok = True
    for i, (f, hf, s) in enumerate(zip(feats, hbs_feats, model.hbs.strides)):
        m = interpolate(mask, size=f.shape[-2:], mode='nearest')
        fg = m > 0.5
        d_fg = ((f - hf).abs()[fg.expand_as(f)].max().item()
                if fg.any() else 0.0)
        d_bg = ((f - hf).abs()[(~fg).expand_as(f)].max().item()
                if (~fg).any() else 0.0)
        print(f'[mask] L{i} stride={s} shape={tuple(f.shape[-2:])} '
              f'fg_max|Δ|={d_fg:.3e} bg_max|Δ|={d_bg:.3e} '
              f'fg_pix={int(fg.sum())}', flush=True)
        if d_fg > 1e-5:
            ok = False
    return ok


def parity_vs_official():
    """Re-run numerical parity against inlined official DNResBlock."""
    from mmdet.models.layers.sethbs import (
        HierarchicalBackgroundSmoothing, kernel_sizes_from_strides)

    class OfficialDNResBlock(nn.Module):
        def __init__(self, in_c=256, reduction=4, kernel_size=3):
            super().__init__()
            padding = (kernel_size - 1) // 2
            self.conv_block = nn.Sequential(
                nn.Conv2d(in_c, in_c // reduction, kernel_size, 1, padding,
                          bias=True),
                nn.ReLU(),
                nn.Conv2d(in_c // reduction, in_c, kernel_size, 1, padding,
                          bias=True))

        def forward(self, x):
            return x + self.conv_block(x)

    strides = (4, 8, 16, 32)
    ks = kernel_sizes_from_strides(strides)
    expected = [(int(math.log2(s)) // 2 * 2) + 1 for s in strides]
    assert ks == expected, (ks, expected)
    ours = HierarchicalBackgroundSmoothing(256, strides, 4)
    official = nn.ModuleList([OfficialDNResBlock(256, 4, k) for k in ks])
    for a, b in zip(ours.denoisers, official):
        b.load_state_dict(a.state_dict())
    torch.manual_seed(0)
    feats = [torch.randn(2, 256, 640 // s, 640 // s) for s in strides]
    mask = torch.zeros(2, 1, 640, 640)
    mask[:, :, 100:200, 150:300] = 1
    with torch.no_grad():
        out_o = ours(tuple(feats), mask)
        out_f = []
        for i, feature in enumerate(feats):
            bm = interpolate(mask, size=feature.shape[-2:], mode='nearest')
            bg = 1 - bm
            dn_bg = official[i](feature * bg)
            out_f.append(dn_bg * bg + feature * bm)
    diffs = [(a - b).abs().max().item() for a, b in zip(out_o, out_f)]
    print(f'[parity] kernels={ks} max_diffs={diffs}', flush=True)
    return max(diffs), ks


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--role', choices=['deeppyr', 'sethbs', 'parity'],
                   required=True)
    p.add_argument('--gpu', type=int, default=0)
    args = p.parse_args()
    device = torch.device(f'cuda:{args.gpu}')
    torch.cuda.set_device(device)

    if args.role == 'parity':
        d, ks = parity_vs_official()
        print('PARITY', 'PASS' if d == 0.0 else f'FAIL diff={d}')
        return

    if args.role == 'deeppyr':
        smoke('configs/cauvis/deeppyr_dinov2_dinohead_4ep_sdgod.py',
              device, iters=2, bs=2, tag='deeppyr')
        return

    # sethbs
    r = smoke('configs/cauvis/sethbs_dinov2_dinohead_4ep_sdgod.py',
              device, iters=2, bs=2, tag='sethbs')
    db, ds = eval_identity(r['model'], device)
    mask_ok = check_mask_coverage(r['model'], device)
    print(f'[sethbs] mask_ok={mask_ok} identity_ok={db < 1e-5 and ds < 1e-5}',
          flush=True)


if __name__ == '__main__':
    main()
