"""Smoke test for DirectionBankDRODINO.

Checks the three things that can silently go wrong: that zero coefficients
reproduce the clean features exactly, that the ascent step produces a finite
budget-respecting perturbation that actually raises the risk, and that the
whole step backpropagates without blowing up memory.
"""
import argparse

import torch
from mmengine.config import Config
from mmengine.dataset import pseudo_collate
from mmengine.registry import init_default_scope
from torch.utils.data import DataLoader

from mmdet.registry import DATASETS, MODELS


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--config',
                   default='configs/cauvis/dirbank_dinov2_dinohead_bs2x8_sdgod.py')
    p.add_argument('--iters', type=int, default=6)
    p.add_argument('--batches', type=int, default=12)
    # The adversary only switches on after warmup, so a randomly initialised
    # detector is the wrong regime to measure it in: the loss barely depends on
    # the features and the ascent direction is noise. Measuring on a trained
    # checkpoint reports the gap where the method actually operates.
    p.add_argument('--checkpoint', default=None)
    return p.parse_args()


def main():
    args = parse_args()
    cfg = Config.fromfile(args.config)
    init_default_scope('mmdet')

    ds_cfg = cfg.train_dataloader.dataset
    ds_cfg = dict(ds_cfg)
    dataset = DATASETS.build(ds_cfg)
    loader = DataLoader(dataset, batch_size=2, num_workers=2, shuffle=False,
                        collate_fn=pseudo_collate)
    print(f'dataset ready: {len(dataset)} images', flush=True)

    model = MODELS.build(cfg.model)
    model.init_weights()
    if args.checkpoint:
        from mmengine.runner import load_checkpoint
        load_checkpoint(model, args.checkpoint, map_location='cpu',
                        strict=False)
        print(f'loaded {args.checkpoint}', flush=True)
    model = model.cuda()
    model.train()
    print(f'bank: {model.num_directions} directions, '
          f'budget {model.shift_norm}', flush=True)
    print('directions:', ', '.join(model.direction_names), flush=True)

    preproc = model.data_preprocessor
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=1e-5)
    scaler = torch.cuda.amp.GradScaler()

    # Check 1: zero coefficients must be a no-op on the backbone features.
    batch = preproc(next(iter(loader)), training=True)
    with torch.no_grad():
        feats = model.backbone(batch['inputs'].cuda())
        zero = model._perturb(feats, feats[0].new_zeros(model.num_directions),
                              batch['data_samples'])
        err = max((a - b).abs().max().item() for a, b in zip(feats, zero))
    print(f'\n[check 1] max |perturbed - clean| at zero coefficients = {err:.3e}')

    # Check 2: a budget-sized step must give the intended standardised norm.
    g = torch.randn(model.num_directions).cuda()
    w = model._worst_coefficients(g)
    realised = (w @ model.unit_directions).norm().item()
    print(f'[check 2] realised shift norm = {realised:.2f} '
          f'(budget {model.shift_norm})')

    # Check 3: the ascent step has to beat a random direction in the same
    # subspace, and it has to do so at a budget the linearisation can support.
    # A one-step method is only worth its extra pass if this table is positive
    # and ordered. One batch is far too noisy to tell the two apart, so the
    # table is averaged over several, and the win rate is reported alongside
    # the means because a single outlier batch can carry a mean on its own.
    budgets = (25.0, 50.0, 100.0, 150.0, 200.0)
    print(f'\n[check 3] ascent vs random over {args.batches} batches')
    model.warmup_iters = 0
    adv_gaps = {b: [] for b in budgets}
    rnd_gaps = {b: [] for b in budgets}
    for i, data in enumerate(loader):
        if i >= args.batches:
            break
        data = preproc(data, training=True)
        samples = data['data_samples']
        with torch.autocast('cuda', dtype=torch.float16):
            with torch.no_grad():
                feats = model.backbone(data['inputs'].cuda())
            coeff = feats[0].new_zeros(model.num_directions,
                                       requires_grad=True)
            base = model._total(
                model._loss_from_backbone(
                    model._perturb(feats, coeff, samples), samples))
            g = model._inner_grad(base, coeff).float()

        def risk_at(vec, budget):
            v = vec / vec.norm().clamp_min(1e-12)
            v = v * (budget
                     / (v @ model.unit_directions).norm().clamp_min(1e-12))
            with torch.autocast('cuda', dtype=torch.float16), torch.no_grad():
                return model._total(
                    model._loss_from_backbone(
                        model._perturb(feats, v.to(feats[0].dtype), samples),
                        samples)).item()

        for budget in budgets:
            adv_gaps[budget].append(risk_at(g, budget) / base.item() - 1)
            rnd_gaps[budget].append(
                sum(risk_at(torch.randn_like(g), budget)
                    for _ in range(3)) / 3 / base.item() - 1)
        del feats, base, g

    print(f'  {"budget":>8}{"ascent":>10}{"random":>10}{"ascent wins":>13}')
    for budget in budgets:
        a, r = adv_gaps[budget], rnd_gaps[budget]
        wins = sum(x > y for x, y in zip(a, r))
        print(f'  {budget:>8.0f}{sum(a) / len(a):>+10.4f}'
              f'{sum(r) / len(r):>+10.4f}{wins:>8}/{len(a):<5}', flush=True)

    # Check 4: with the weights held fixed, the gap has to be positive on every
    # batch. Anything else means the ascent step, not the training dynamics, is
    # at fault. The fallback flag says whether the inner gradient was unusable
    # and a random direction was substituted.
    print('\n[check 4] gap across batches, weights frozen')
    model.warmup_iters = 0
    print(f'  {"batch":>6}{"clean":>9}{"worst":>9}{"gap":>9}{"fallback":>10}')
    for i, data in enumerate(loader):
        if i >= args.batches:
            break
        data = preproc(data, training=True)
        with torch.autocast('cuda', dtype=torch.float16):
            losses = model.loss(data['inputs'].cuda(), data['data_samples'])
        clean = sum(v for k, v in losses.items()
                    if 'loss' in k and k != 'loss_dirbank').item()
        print(f'  {i:>6}{clean:>9.3f}{losses["dirbank_risk"].item():>9.3f}'
              f'{losses["dirbank_risk_gap"].item():>+9.4f}'
              f'{losses["dirbank_fallback"].item():>10.0f}', flush=True)
        del losses

    print('\n[check 5] training steps')
    model.warmup_iters = 2  # exercise both branches within a short run
    for i, data in enumerate(loader):
        if i >= args.iters:
            break
        data = preproc(data, training=True)
        with torch.autocast('cuda', dtype=torch.float16):
            losses = model.loss(data['inputs'].cuda(), data['data_samples'])
        total = sum(v for k, v in losses.items() if 'loss' in k)
        opt.zero_grad(set_to_none=True)
        scaler.scale(total).backward()
        scaler.unscale_(opt)
        gnorm = torch.nn.utils.clip_grad_norm_(params, 0.1)
        scaler.step(opt)
        scaler.update()
        gap = losses.get('dirbank_risk_gap')
        mem = torch.cuda.max_memory_allocated() / 2 ** 30
        print(f'  iter {i}: loss={total.item():.3f}  '
              f'risk_gap={gap.item() if gap is not None else float("nan"):+.4f}  '
              f'grad_norm={gnorm:.2f}  peak_mem={mem:.1f}GB', flush=True)


if __name__ == '__main__':
    main()
