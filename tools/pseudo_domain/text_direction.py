"""Necessary-condition check for a language-driven candidate set.

The measured source-to-target directions are the ground truth: they are what a
synthesised perturbation has to imitate. This script asks whether a direction
built purely from text, with no target image ever seen, points the same way.

The test runs inside CLIP's own space, where image and text are aligned by
construction. That makes it a lower bound on what any bridge into a
non-text-aligned backbone could achieve: if language cannot describe this
dataset's shift here, it will not describe it after a projection either.

Two controls keep the result honest. A shuffled-prompt control pairs each
target with another target's text to show the cosine is not an artefact of the
modality gap, and a random-direction control gives the chance level in 768
dimensions.
"""
import argparse
import os.path as osp

import numpy as np
import torch
from transformers import CLIPModel, CLIPTokenizer

SOURCE = 'daytime_sunny'

# One neutral source description and several target descriptions each, so the
# result does not hinge on a single lucky phrasing.
SRC_PROMPTS = [
    'driving on a clear day',
    'a photo taken while driving in bright daytime sunshine',
    'a dashcam photo of a street on a sunny day',
]
TGT_PROMPTS = {
    'daytime_foggy': [
        'driving in fog',
        'a photo taken while driving in thick foggy weather',
        'a dashcam photo of a street in dense fog',
    ],
    'dusk_rainy': [
        'driving in the rain at dusk',
        'a photo taken while driving in rain at sunset',
        'a dashcam photo of a wet street at dusk in the rain',
    ],
    'night_rainy': [
        'driving at night in the rain',
        'a photo taken while driving on a rainy night',
        'a dashcam photo of a wet street at night in the rain',
    ],
    'Night-Sunny': [
        'driving at night',
        'a photo taken while driving at night with clear weather',
        'a dashcam photo of a street at night',
    ],
}


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--feat-dir', default='work_dirs/pseudo_domain')
    p.add_argument('--model', default='openai/clip-vit-large-patch14')
    p.add_argument('--seed', type=int, default=0)
    return p.parse_args()


def unit(v):
    return v / (np.linalg.norm(v) + 1e-12)


def main():
    args = parse_args()
    rng = np.random.default_rng(args.seed)

    embs = {}
    for d in [SOURCE] + list(TGT_PROMPTS):
        path = osp.join(args.feat_dir, f'clip_{d}.npz')
        embs[d] = np.load(path, allow_pickle=True)['emb'].astype(np.float64)
        print(f'loaded {d:<16}{embs[d].shape}')
    targets = list(TGT_PROMPTS)

    model = CLIPModel.from_pretrained(args.model).eval()
    tok = CLIPTokenizer.from_pretrained(args.model)

    def text_emb(prompts):
        with torch.no_grad():
            t = tok(prompts, padding=True, return_tensors='pt')
            e = model.get_text_features(**t).numpy().astype(np.float64)
        return e.mean(0)

    t_src = text_emb(SRC_PROMPTS)
    t_tgt = {d: text_emb(p) for d, p in TGT_PROMPTS.items()}

    c_src = embs[SOURCE].mean(0)
    img_dir = {d: unit(embs[d].mean(0) - c_src) for d in targets}
    txt_dir = {d: unit(t_tgt[d] - t_src) for d in targets}

    print('\n=== does a text-only direction match the real domain shift? ===')
    print('cosine between text(target)-text(source) and '
          'image(target)-image(source), in CLIP space\n')
    print(f'{"target":<16}{"cosine":>10}{"mismatched":>12}{"random":>9}')

    rand = rng.normal(size=(2000, embs[SOURCE].shape[1]))
    rand = rand / np.linalg.norm(rand, axis=1, keepdims=True)
    for d in targets:
        on = float(np.dot(txt_dir[d], img_dir[d]))
        # Pair this target's image direction with every *other* target's text.
        off = np.mean([float(np.dot(txt_dir[o], img_dir[d]))
                       for o in targets if o != d])
        chance = float(np.abs(rand @ img_dir[d]).mean())
        print(f'{d:<16}{on:>10.3f}{off:>12.3f}{chance:>9.3f}')

    print('\n=== full cosine matrix: text prompt (row) vs image shift (col) ===')
    print(f'{"":<16}' + ''.join(f'{d[:13]:>15}' for d in targets))
    for r in targets:
        print(f'{r:<16}' + ''.join(
            f'{float(np.dot(txt_dir[r], img_dir[c])):>15.3f}' for c in targets))

    print('\n=== how far along the real shift does the text direction reach? ===')
    print('projection of the true shift onto the unit text direction, '
          'against the true shift length\n')
    print(f'{"target":<16}{"true len":>10}{"projection":>12}{"covered":>9}')
    for d in targets:
        true_vec = embs[d].mean(0) - c_src
        proj = float(np.dot(true_vec, txt_dir[d]))
        print(f'{d:<16}{np.linalg.norm(true_vec):>10.3f}{proj:>12.3f}'
              f'{proj / np.linalg.norm(true_vec):>8.1%}')


if __name__ == '__main__':
    main()
