"""Robustness checks for the mapped text direction.

The headline number, a 0.873 cosine between a prompt-derived direction and the
real DINOv2 shift to Night-Sunny, is high enough that it deserves to be
attacked before anything is built on it. Four attacks:

  A  split-half stability: fit the map on disjoint halves of the source and
     check the two mapped directions agree with each other and with the truth,
  B  dominant-axis ablation: project out the leading source principal
     components; if the agreement was only a global day-night brightness axis
     it should collapse,
  C  prompt sensitivity: per-prompt spread, plus unrelated prompts as a null
     that should score near zero,
  D  a retrieval baseline: rank source images by CLIP similarity to the target
     prompt and take the top-minus-bottom DINOv2 direction. It needs no learned
     map, so the map has to beat it to be worth having.
"""
import argparse
import os.path as osp

import numpy as np
import torch
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge
from transformers import CLIPModel, CLIPTokenizer

from clip_to_dinov2 import load
from text_direction import SOURCE, SRC_PROMPTS, TGT_PROMPTS, unit

NULL_PROMPTS = [
    'a photo of a cat sitting on a sofa',
    'a close-up of a bowl of fruit',
    'an abstract painting in a museum',
]


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--feat-dir', default='work_dirs/pseudo_domain')
    p.add_argument('--model', default='openai/clip-vit-large-patch14')
    p.add_argument('--alpha', type=float, default=100.0)
    p.add_argument('--retrieval-frac', type=float, default=0.1)
    return p.parse_args()


def main():
    args = parse_args()
    targets = list(TGT_PROMPTS)

    dino, clip = {}, {}
    for d in [SOURCE] + targets:
        dino[d], clip[d] = load(args.feat_dir, d)
    print(f'source: {dino[SOURCE].shape[0]} images')

    d_mu, d_sd = dino[SOURCE].mean(0), dino[SOURCE].std(0) + 1e-6
    c_mu, c_sd = clip[SOURCE].mean(0), clip[SOURCE].std(0) + 1e-6
    dz = {k: (v - d_mu) / d_sd for k, v in dino.items()}
    cz = {k: (v - c_mu) / c_sd for k, v in clip.items()}
    c_src = dz[SOURCE].mean(0)
    true = {d: unit(dz[d].mean(0) - c_src) for d in targets}

    model = CLIPModel.from_pretrained(args.model).eval()
    tok = CLIPTokenizer.from_pretrained(args.model)

    def text_emb(prompts):
        with torch.no_grad():
            t = tok(prompts, padding=True, return_tensors='pt')
            return model.get_text_features(**t).numpy().astype(np.float64).mean(0)

    t_src = text_emb(SRC_PROMPTS)

    def fit(idx):
        return Ridge(alpha=args.alpha).fit(cz[SOURCE][idx], dz[SOURCE][idx]).coef_

    def mapped(W, prompts):
        return unit(W @ ((text_emb(prompts) - t_src) / c_sd))

    n = len(dz[SOURCE])
    rng = np.random.default_rng(0)
    perm = rng.permutation(n)
    h1, h2 = perm[:n // 2], perm[n // 2:]
    W_full, W1, W2 = fit(np.arange(n)), fit(h1), fit(h2)

    print('\n=== A. split-half stability of the mapped text direction ===')
    print(f'{"target":<16}{"half1 vs half2":>16}{"half1 vs true":>15}'
          f'{"half2 vs true":>15}{"full vs true":>14}')
    for d in targets:
        m1, m2, mf = (mapped(W, TGT_PROMPTS[d]) for W in (W1, W2, W_full))
        print(f'{d:<16}{float(np.dot(m1, m2)):>16.3f}'
              f'{float(np.dot(m1, true[d])):>15.3f}'
              f'{float(np.dot(m2, true[d])):>15.3f}'
              f'{float(np.dot(mf, true[d])):>14.3f}')

    print('\n=== B. after projecting out the leading source directions ===')
    pca = PCA(n_components=16, random_state=0).fit(
        dz[SOURCE][rng.choice(n, 6000, replace=False)])
    print(f'{"target":<16}{"full":>9}{"-top1":>9}{"-top3":>9}{"-top5":>9}'
          f'{"-top10":>9}')
    for d in targets:
        m = mapped(W_full, TGT_PROMPTS[d])
        row = f'{d:<16}{float(np.dot(m, true[d])):>9.3f}'
        for k in (1, 3, 5, 10):
            B = pca.components_[:k]
            mk, tk = m - B.T @ (B @ m), true[d] - B.T @ (B @ true[d])
            row += f'{float(np.dot(unit(mk), unit(tk))):>9.3f}'
        print(row)

    print('\n=== C. prompt sensitivity and an unrelated-prompt null ===')
    print(f'{"target":<16}{"per-prompt cosines":<34}{"mean":>8}{"null":>8}')
    null_dir = mapped(W_full, NULL_PROMPTS)
    for d in targets:
        cs = [float(np.dot(mapped(W_full, [p]), true[d])) for p in TGT_PROMPTS[d]]
        s = '  '.join(f'{c:+.3f}' for c in cs)
        print(f'{d:<16}{s:<34}{np.mean(cs):>8.3f}'
              f'{float(np.dot(null_dir, true[d])):>8.3f}')

    print('\n=== D. retrieval baseline: no learned map ===')
    print('rank source images by CLIP similarity to the prompt, take the '
          'top decile minus the bottom decile\n')
    k = int(args.retrieval_frac * n)
    src_clip = clip[SOURCE] / np.linalg.norm(clip[SOURCE], axis=1, keepdims=True)
    print(f'{"target":<16}{"retrieval":>11}{"mapped text":>13}')
    for d in targets:
        q = text_emb(TGT_PROMPTS[d])
        sim = src_clip @ (q / np.linalg.norm(q))
        order = np.argsort(sim)
        ret = unit(dz[SOURCE][order[-k:]].mean(0) - dz[SOURCE][order[:k]].mean(0))
        print(f'{d:<16}{float(np.dot(ret, true[d])):>11.3f}'
              f'{float(np.dot(mapped(W_full, TGT_PROMPTS[d]), true[d])):>13.3f}')


if __name__ == '__main__':
    main()
