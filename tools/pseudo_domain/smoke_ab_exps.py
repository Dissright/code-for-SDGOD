"""Smoke test Exp A (deeppyr) and Exp B (sethbs). No full training."""
import argparse
import os
import os.path as osp
import shutil
import time

import torch
from mmengine.config import Config
from mmengine.registry import init_default_scope
from mmengine.runner import Runner

from mmdet.registry import MODELS
from mmdet.structures import DetDataSample
from mmdet.structures.bbox import HorizontalBoxes
from mmengine.structures import InstanceData


def fake_batch(device, bs=2, h=640, w=640, n_box=3):
    imgs = torch.randn(bs, 3, h, w, device=device)
    samples = []
    for i in range(bs):
        ds = DetDataSample()
        ds.set_metainfo(dict(
            img_shape=(h, w), ori_shape=(h, w), scale_factor=(1., 1.),
            pad_shape=(h, w), batch_input_shape=(h, w),
            img_id=i, img_path=f'fake_{i}.jpg'))
        gt = InstanceData()
        # Plain Tensor: DN query generator divides bboxes by image factor.
        boxes = torch.tensor(
            [[40 + 30 * j, 50 + 20 * j, 120 + 30 * j, 160 + 20 * j]
             for j in range(n_box)], dtype=torch.float32, device=device)
        gt.bboxes = boxes
        gt.labels = torch.zeros(n_box, dtype=torch.long, device=device)
        ds.gt_instances = gt
        samples.append(ds)
    return imgs, samples


def smoke_train(cfg_path, device, iters=5, bs=2):
    init_default_scope('mmdet')
    cfg = Config.fromfile(cfg_path)
    model = MODELS.build(cfg.model).to(device)
    model.train()
    # frozen backbone
    if hasattr(model, 'backbone'):
        model.backbone.eval()
        for p in model.backbone.parameters():
            p.requires_grad = False
    opt = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad], lr=1e-4)
    torch.cuda.reset_peak_memory_stats(device)
    torch.cuda.synchronize()
    t0 = time.time()
    losses_last = None
    for i in range(iters):
        imgs, samples = fake_batch(device, bs=bs)
        opt.zero_grad(set_to_none=True)
        losses = model.loss(imgs, samples)
        loss = sum(v for v in losses.values() if torch.is_tensor(v))
        loss.backward()
        opt.step()
        losses_last = {k: float(v.detach()) for k, v in losses.items()
                       if torch.is_tensor(v)}
        print(f'  iter {i}: loss={float(loss):.3f} '
              f'n_keys={len(losses_last)}', flush=True)
    torch.cuda.synchronize()
    dt = (time.time() - t0) / iters
    peak = torch.cuda.max_memory_allocated(device) / (1024 ** 3)
    return dt, peak, losses_last


@torch.no_grad()
def eval_identity(cfg_hbs, device):
    """HBS eval outputs must match FrozenDINO with shared weights."""
    init_default_scope('mmdet')
    cfg = Config.fromfile(cfg_hbs)
    model_hbs = MODELS.build(cfg.model).to(device).eval()
    # build a FrozenDINO twin and copy overlapping weights
    cfg_base = Config.fromfile(
        'configs/cauvis/dinov2_freeze_dinohead_bs2x8_sdgod.py')
    model_base = MODELS.build(cfg_base.model).to(device).eval()
    base_sd = model_base.state_dict()
    hbs_sd = model_hbs.state_dict()
    shared = {k: v for k, v in hbs_sd.items() if k in base_sd
              and v.shape == base_sd[k].shape}
    model_base.load_state_dict(shared, strict=False)
    # also load shared into hbs from the same random base for fairness
    # actually both randomly init - better: copy ALL overlapping from hbs→base
    model_base.load_state_dict(
        {k: hbs_sd[k] for k in base_sd if k in hbs_sd
         and base_sd[k].shape == hbs_sd[k].shape},
        strict=False)

    imgs, samples = fake_batch(device, bs=1)
    # predict needs data samples without requiring grad
    out_hbs = model_hbs.predict(imgs, samples, rescale=False)
    out_base = model_base.predict(imgs, samples, rescale=False)
    b0 = out_base[0].pred_instances.bboxes
    b1 = out_hbs[0].pred_instances.bboxes
    if hasattr(b0, 'tensor'):
        b0, b1 = b0.tensor, b1.tensor
    s0 = out_base[0].pred_instances.scores
    s1 = out_hbs[0].pred_instances.scores
    db = (b0 - b1).abs().max().item() if b0.numel() else 0.0
    ds = (s0 - s1).abs().max().item() if s0.numel() else 0.0
    print(f'  eval identity max|Δbox|={db:.3e} max|Δscore|={ds:.3e}')
    return db < 1e-5 and ds < 1e-5


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--gpu', type=int, default=5)
    p.add_argument('--iters', type=int, default=3)
    args = p.parse_args()
    device = torch.device(f'cuda:{args.gpu}')
    torch.cuda.set_device(device)

    results = {}
    for name, cfg in [
        ('deeppyr', 'configs/cauvis/deeppyr_dinov2_dinohead_4ep_sdgod.py'),
        ('sethbs', 'configs/cauvis/sethbs_dinov2_dinohead_4ep_sdgod.py'),
    ]:
        print(f'=== smoke {name} ===', flush=True)
        # use bs=2 for smoke to reduce OOM risk on aux path; real train uses 4
        dt, peak, losses = smoke_train(cfg, device, iters=args.iters, bs=2)
        results[name] = (dt, peak, losses)
        print(f'  sec/iter={dt:.2f} peak_mem={peak:.2f} GiB', flush=True)

    print('=== eval identity (sethbs vs FrozenDINO) ===', flush=True)
    ok = eval_identity(
        'configs/cauvis/sethbs_dinov2_dinohead_4ep_sdgod.py', device)
    print('  identity', 'PASS' if ok else 'FAIL', flush=True)

    # estimate 4ep wall time from baseline_4ep: 4849 iters/ep, real bs=4
    # scale smoke dt roughly (bs=2 → bs=4 ~1.6-2x; report both)
    print('=== estimates (4 ep × 4849 iters, rough) ===', flush=True)
    for name, (dt, peak, _) in results.items():
        # conservative: 1.8x for doubling batch + amp
        dt4 = dt * 1.8
        hours = 4849 * 4 * dt4 / 3600
        print(f'  {name}: ~{hours:.1f} h/run (peak_smoke={peak:.1f} GiB, '
              f'smoke_bs=2)', flush=True)


if __name__ == '__main__':
    main()
