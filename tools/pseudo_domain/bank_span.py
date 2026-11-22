"""Combine the language and augmentation directions into one candidate bank and
measure what it spans.

Robustness to a subspace implies robustness to everything inside it, so the
quantity that matters for a worst-case objective is how much of the real shift
lies in the span of the bank, not how good any single direction is.

Two rules keep the measurement honest. The language vocabulary is generic and
fixed in advance, describing driving conditions rather than the named target
domains, so no target knowledge leaks into the prompt choice. And every span is
reported next to the span of a random subspace of the same size, since adding
directions raises coverage on its own.

The greedy subset tells us how small a bank can be, which matters because the
per-step cost of the worst-case search grows with the bank.
"""
import argparse
import os.path as osp

import numpy as np
import torch
from sklearn.linear_model import Ridge
from transformers import CLIPModel, CLIPTokenizer

from text_direction import SOURCE, SRC_PROMPTS, TGT_PROMPTS, unit

# Fixed a priori. These name driving conditions in general, not the four
# evaluation domains, so the bank does not encode knowledge of the targets.
VOCAB = [
    'driving at night',
    'driving in the rain',
    'driving in fog',
    'driving in snow',
    'driving at dusk',
    'driving under overcast sky',
    'driving into bright sun glare',
    'driving on a wet road',
    'driving in a sandstorm',
    'driving in heavy traffic smog',
    'a blurry photo taken while driving fast',
    'a grainy low-light photo taken while driving',
]


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--feat-dir', default='work_dirs/pseudo_domain')
    p.add_argument('--aug', default='work_dirs/pseudo_domain/aug_feats.npz')
    p.add_argument('--model', default='openai/clip-vit-large-patch14')
    p.add_argument('--alpha', type=float, default=100.0)
    p.add_argument('--out', default='work_dirs/pseudo_domain/direction_bank.npz')
    return p.parse_args()


def span_cos(B, v):
    """Cosine between a unit vector and its projection on the span of rows B."""
    Q, _ = np.linalg.qr(np.stack([unit(b) for b in B]).T)
    return float(np.linalg.norm(Q @ (Q.T @ v)))


def main():
    args = parse_args()
    targets = list(TGT_PROMPTS)

    src = np.load(osp.join(args.feat_dir, f'{SOURCE}.npz'), allow_pickle=True)
    s_feat = src['style'].astype(np.float64)
    mu, sd = s_feat.mean(0), s_feat.std(0) + 1e-6
    sz = (s_feat - mu) / sd
    c_src = sz.mean(0)
    dim = sz.shape[1]

    true = {}
    for d in targets:
        t = np.load(osp.join(args.feat_dir, f'{d}.npz'),
                    allow_pickle=True)['style'].astype(np.float64)
        true[d] = unit(((t - mu) / sd).mean(0) - c_src)

    # Augmentation directions, paired over the same images.
    z = np.load(args.aug, allow_pickle=True)
    clean = (z['identity'].astype(np.float64) - mu) / sd
    aug_dirs = {
        n: ((z[n].astype(np.float64) - mu) / sd - clean).mean(0)
        for n in z.files if n not in ('paths', 'identity')
    }

    # Language directions, carried over by a map fit on source images only.
    s_clip = np.load(osp.join(args.feat_dir, f'clip_{SOURCE}.npz'),
                     allow_pickle=True)['emb'].astype(np.float64)
    c_mu, c_sd = s_clip.mean(0), s_clip.std(0) + 1e-6
    W = Ridge(alpha=args.alpha).fit((s_clip - c_mu) / c_sd, sz).coef_

    model = CLIPModel.from_pretrained(args.model).eval()
    tok = CLIPTokenizer.from_pretrained(args.model)

    def text_emb(prompts):
        with torch.no_grad():
            t = tok(prompts, padding=True, return_tensors='pt')
            return model.get_text_features(**t).numpy().astype(np.float64).mean(0)

    t_src = text_emb(SRC_PROMPTS)
    txt_dirs = {f'txt:{p[:28]}': W @ ((text_emb([p]) - t_src) / c_sd)
                for p in VOCAB}

    rng = np.random.default_rng(0)

    def chance(k):
        R = rng.normal(size=(k, dim))
        return float(np.mean([span_cos(R, true[d]) for d in targets]))

    print('=== span of each bank, against a random subspace of equal size ===')
    print(f'{"bank":<22}{"k":>4}' + ''.join(f'{d[:13]:>15}' for d in targets)
          + f'{"mean":>8}{"random":>8}')
    banks = {
        'augmentation only': aug_dirs,
        'language only': txt_dirs,
        'language + augmentation': {**aug_dirs, **txt_dirs},
    }
    for name, bank in banks.items():
        B = list(bank.values())
        cs = [span_cos(B, true[d]) for d in targets]
        print(f'{name:<22}{len(B):>4}' + ''.join(f'{c:>15.3f}' for c in cs)
              + f'{np.mean(cs):>8.3f}{chance(len(B)):>8.3f}')

    print('\n=== greedy subset of the combined bank ===')
    print('at each step add the direction that most raises the mean span\n')
    full = {**aug_dirs, **txt_dirs}
    chosen, remaining = [], dict(full)
    print(f'{"k":>3}  {"added":<34}' + ''.join(f'{d[:11]:>13}' for d in targets)
          + f'{"mean":>8}{"random":>8}')
    for k in range(1, 9):
        best, best_score = None, -1
        for n, v in remaining.items():
            B = [full[c] for c in chosen] + [v]
            s = np.mean([span_cos(B, true[d]) for d in targets])
            if s > best_score:
                best, best_score = n, s
        chosen.append(best)
        remaining.pop(best)
        B = [full[c] for c in chosen]
        cs = [span_cos(B, true[d]) for d in targets]
        print(f'{k:>3}  {best:<34}' + ''.join(f'{c:>13.3f}' for c in cs)
              + f'{np.mean(cs):>8.3f}{chance(k):>8.3f}')

    names = list(full)
    np.savez_compressed(
        args.out,
        names=np.array(names),
        directions=np.stack([full[n] for n in names]).astype(np.float32),
        greedy=np.array(chosen),
        style_mean=mu.astype(np.float32),
        style_std=sd.astype(np.float32))
    print(f'\nsaved {len(names)} directions to {osp.abspath(args.out)}')


if __name__ == '__main__':
    main()
