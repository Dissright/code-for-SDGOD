"""Which bank directions does the adversary actually pick?

On a trained checkpoint, run the same inner ascent the training loss uses and
record the resulting coefficient vector. If most of the mass sits on one or
two axes (e.g. darken_rain), the method has collapsed into a specialised
weather augmenter rather than a multi-domain worst-case trainer — which would
explain a single-domain gain and the rest flat or down.
"""
import argparse

import numpy as np
import torch
from mmengine.config import Config
from mmengine.dataset import pseudo_collate
from mmengine.registry import init_default_scope
from mmengine.runner import load_checkpoint
from torch.utils.data import DataLoader

from mmdet.registry import DATASETS, MODELS


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--config',
                   default='configs/cauvis/dirbank_dinov2_dinohead_2gpu_sdgod.py')
    p.add_argument('--checkpoint',
                   default='work_dirs/dirbank_12ep_2gpu/epoch_12.pth')
    p.add_argument('--batches', type=int, default=200)
    p.add_argument('--batch-size', type=int, default=2)
    # Full VOC parse under swap pressure can take tens of minutes before the
    # first CUDA call. A short ann_file keeps the diagnosis itself cheap.
    p.add_argument('--ann-file', default=None,
                   help='override train ann_file (e.g. a 500-line subset)')
    return p.parse_args()


def main():
    args = parse_args()
    cfg = Config.fromfile(args.config)
    init_default_scope('mmdet')

    ds_cfg = dict(cfg.train_dataloader.dataset)
    if args.ann_file:
        ds_cfg['ann_file'] = args.ann_file
        print(f'using subset ann_file={args.ann_file}', flush=True)
    dataset = DATASETS.build(ds_cfg)
    loader = DataLoader(dataset, batch_size=args.batch_size, num_workers=4,
                        shuffle=False, collate_fn=pseudo_collate)
    print(f'dataset ready: {len(dataset)} images', flush=True)

    model = MODELS.build(cfg.model)
    model.init_weights()
    load_checkpoint(model, args.checkpoint, map_location='cpu', strict=False)
    print(f'loaded {args.checkpoint}', flush=True)
    model = model.cuda().train()
    # Force the adversary on immediately; warmup is already long past in the
    # checkpoint we are measuring.
    model.warmup_iters = 0
    names = list(model.direction_names)
    k = model.num_directions
    print(f'bank ({k}): {", ".join(names)}', flush=True)
    print(f'budget={model.shift_norm}, measuring {args.batches} batches',
          flush=True)

    preproc = model.data_preprocessor
    coeffs = []
    gaps = []
    fallbacks = 0

    for i, data in enumerate(loader):
        if i >= args.batches:
            break
        data = preproc(data, training=True)
        with torch.autocast('cuda', dtype=torch.float16):
            losses = model.loss(data['inputs'].cuda(), data['data_samples'])
        # Recompute the worst coefficients explicitly so we get the vector,
        # not just the absmax scalar the loss logs.
        with torch.no_grad():
            feats = model.backbone(data['inputs'].cuda())
        coeff = feats[0].new_zeros(k, requires_grad=True)
        with torch.autocast('cuda', dtype=torch.float16):
            clean = model._total(
                model._loss_from_backbone(
                    model._perturb(feats, coeff, data['data_samples']),
                    data['data_samples']))
            g = model._inner_grad(clean, coeff)
        with torch.no_grad():
            worst = model._worst_coefficients(g.float())
        coeffs.append(worst.detach().float().cpu().numpy())
        gaps.append(float(losses['dirbank_risk_gap'].item()))
        fallbacks += int(losses['dirbank_fallback'].item())
        if (i + 1) % 20 == 0:
            print(f'  {i + 1}/{args.batches}  '
                  f'mean_gap={np.mean(gaps):+.4f}  '
                  f'fallback={fallbacks}', flush=True)
        del losses, feats, clean, g, worst

    C = np.stack(coeffs, axis=0)  # [N, K]
    gaps = np.asarray(gaps)
    abs_mean = np.abs(C).mean(axis=0)
    signed_mean = C.mean(axis=0)
    # Soft selection: L1-normalised absolute weight per batch, then average.
    soft = np.abs(C) / np.abs(C).sum(axis=1, keepdims=True).clip(1e-12)
    soft_mean = soft.mean(axis=0)
    # Hard selection: which axis has the largest |coeff| on each batch.
    hard = np.bincount(np.abs(C).argmax(axis=1), minlength=k) / len(C)

    print('\n=== adversary coefficient diagnosis ===')
    print(f'batches={len(C)}  fallback={fallbacks}/{len(C)}  '
          f'mean_gap={gaps.mean():+.4f}  '
          f'frac_gap>0={(gaps > 0).mean():.2f}')
    print(f'{"name":<36}{"|c| mean":>10}{"c mean":>10}'
          f'{"soft share":>12}{"hard win":>10}')
    order = np.argsort(-abs_mean)
    for j in order:
        print(f'{names[j]:<36}{abs_mean[j]:>10.2f}{signed_mean[j]:>+10.2f}'
              f'{soft_mean[j]:>12.3f}{hard[j]:>10.3f}')

    # Pairwise: how often does the top-1 winner co-occur with a large
    # secondary axis (|c_j| > half of top-1).
    print('\n=== secondary axes when each direction wins ===')
    winners = np.abs(C).argmax(axis=1)
    for j in order:
        mask = winners == j
        if mask.sum() == 0:
            continue
        sub = np.abs(C[mask])
        top = sub[:, j]
        secondary = (sub > 0.5 * top[:, None])
        secondary[:, j] = False
        rates = secondary.mean(axis=0)
        extras = [(names[t], rates[t]) for t in np.argsort(-rates) if rates[t] > 0.05]
        extras_s = ', '.join(f'{n}:{r:.2f}' for n, r in extras[:4]) or '(alone)'
        print(f'  {names[j]:<28} wins {mask.mean():.1%}  with {extras_s}')

    out = 'work_dirs/pseudo_domain/diag_coeff_select.npz'
    np.savez(out, names=np.array(names), coeffs=C, gaps=gaps)
    print(f'\nwrote {out}', flush=True)


if __name__ == '__main__':
    main()
