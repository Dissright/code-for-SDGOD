"""Carry a text-derived direction into DINOv2 style space without a text-aligned
backbone.

Every source image has both a CLIP embedding and a DINOv2 style descriptor, so
the source domain alone provides paired supervision for a map from one space to
the other. Fitting that map needs no text alignment training and no external
bridge weights. Steering is then done in CLIP space, where text lives, and
pushed through the map.

The check that matters is whether the mapped text direction agrees with the
measured source-to-target direction in DINOv2 space. That direction is the
ground truth a synthesised perturbation has to imitate, and the source-internal
alternative covered only 11% of it.

The map is fit on source images only, so predicting a night shift is a genuine
extrapolation. Ridge regression is held out across source images to show the
map generalises at all before any extrapolation claim is made.
"""
import argparse
import os.path as osp

import numpy as np
import torch
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold
from transformers import CLIPModel, CLIPTokenizer

from text_direction import SOURCE, SRC_PROMPTS, TGT_PROMPTS, unit


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--feat-dir', default='work_dirs/pseudo_domain')
    p.add_argument('--model', default='openai/clip-vit-large-patch14')
    p.add_argument('--alpha', type=float, default=100.0)
    return p.parse_args()


def load(feat_dir, domain):
    dino = np.load(osp.join(feat_dir, f'{domain}.npz'), allow_pickle=True)
    clip = np.load(osp.join(feat_dir, f'clip_{domain}.npz'), allow_pickle=True)
    dp = [str(x) for x in dino['paths']]
    cp = [str(x) for x in clip['paths']]
    assert dp == cp, f'{domain}: path lists differ between the two feature sets'
    return dino['style'].astype(np.float64), clip['emb'].astype(np.float64)


def main():
    args = parse_args()
    targets = list(TGT_PROMPTS)

    dino, clip = {}, {}
    for d in [SOURCE] + targets:
        dino[d], clip[d] = load(args.feat_dir, d)
        print(f'loaded {d:<16}dino={dino[d].shape} clip={clip[d].shape}')

    # Standardise both sides with source statistics so the regression is not
    # dominated by a few high-variance channels.
    d_mu, d_sd = dino[SOURCE].mean(0), dino[SOURCE].std(0) + 1e-6
    c_mu, c_sd = clip[SOURCE].mean(0), clip[SOURCE].std(0) + 1e-6
    dz = {k: (v - d_mu) / d_sd for k, v in dino.items()}
    cz = {k: (v - c_mu) / c_sd for k, v in clip.items()}

    print('\n=== does the CLIP -> DINOv2 style map generalise within source? ===')
    x, y = cz[SOURCE], dz[SOURCE]
    scores = []
    for tr, te in KFold(5, shuffle=True, random_state=0).split(x):
        r = Ridge(alpha=args.alpha).fit(x[tr], y[tr])
        pred = r.predict(x[te])
        ss_res = ((y[te] - pred) ** 2).sum()
        ss_tot = ((y[te] - y[tr].mean(0)) ** 2).sum()
        scores.append(1 - ss_res / ss_tot)
    print(f'held-out R^2 across source images = {np.mean(scores):.3f} '
          f'+- {np.std(scores):.3f}')

    ridge = Ridge(alpha=args.alpha).fit(x, y)
    W = ridge.coef_  # maps standardised CLIP -> standardised DINOv2 style

    model = CLIPModel.from_pretrained(args.model).eval()
    tok = CLIPTokenizer.from_pretrained(args.model)

    def text_emb(prompts):
        with torch.no_grad():
            t = tok(prompts, padding=True, return_tensors='pt')
            return model.get_text_features(**t).numpy().astype(np.float64).mean(0)

    t_src = text_emb(SRC_PROMPTS)

    print('\n=== mapped text direction vs the real DINOv2 shift ===')
    print('"text" uses only a prompt; "clip-oracle" replaces the prompt with '
          'the real CLIP image shift,\nwhich upper-bounds what the map can '
          'deliver; "source-internal" is the best weather subgroup.\n')
    print(f'{"target":<16}{"text cos":>10}{"text cover":>12}'
          f'{"oracle cos":>12}{"oracle cover":>14}')

    c_src_dino = dz[SOURCE].mean(0)
    for d in targets:
        true_vec = dz[d].mean(0) - c_src_dino
        true_u = unit(true_vec)

        # Text-only: direction comes from language, never from target images.
        txt_clip_dir = (text_emb(TGT_PROMPTS[d]) - t_src) / c_sd
        mapped = unit(W @ txt_clip_dir)

        # Oracle: the same map, but fed the real CLIP-space image shift. This
        # isolates how much of the loss is the map versus the prompt.
        orc_clip_dir = cz[d].mean(0) - cz[SOURCE].mean(0)
        mapped_orc = unit(W @ orc_clip_dir)

        print(f'{d:<16}'
              f'{float(np.dot(mapped, true_u)):>10.3f}'
              f'{float(np.dot(true_vec, mapped)) / np.linalg.norm(true_vec):>11.1%}'
              f'{float(np.dot(mapped_orc, true_u)):>12.3f}'
              f'{float(np.dot(true_vec, mapped_orc)) / np.linalg.norm(true_vec):>13.1%}')

    print('\n=== control: mismatched prompts (should be clearly lower) ===')
    print(f'{"":<16}' + ''.join(f'{d[:13]:>15}' for d in targets))
    for r in targets:
        mapped = unit(W @ ((text_emb(TGT_PROMPTS[r]) - t_src) / c_sd))
        row = f'{r:<16}'
        for c in targets:
            true_u = unit(dz[c].mean(0) - c_src_dino)
            row += f'{float(np.dot(mapped, true_u)):>15.3f}'
        print(row)


if __name__ == '__main__':
    main()
