"""Extract CLIP image embeddings for the exact images already used for the
DINOv2 style descriptors.

This supports a necessary-condition check for any language-driven method: if a
text direction cannot predict the real source-to-target shift inside CLIP's own
space, where image and text are aligned by construction, then it will not
survive a projection into a non-text-aligned backbone either. Reusing the
stored path lists keeps the two feature sets comparable image for image.
"""
import argparse
import os.path as osp
import time

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from transformers import CLIPImageProcessor, CLIPModel

DOMAINS = ['daytime_sunny', 'daytime_foggy', 'dusk_rainy', 'night_rainy',
           'Night-Sunny']


class PathDataset(Dataset):

    def __init__(self, paths, processor):
        self.paths = paths
        self.processor = processor

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        img = Image.open(self.paths[i]).convert('RGB')
        px = self.processor(images=img, return_tensors='pt')['pixel_values'][0]
        return px


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--feat-dir', default='work_dirs/pseudo_domain')
    p.add_argument('--model', default='openai/clip-vit-large-patch14')
    p.add_argument('--batch-size', type=int, default=32)
    p.add_argument('--num-workers', type=int, default=6)
    return p.parse_args()


def main():
    args = parse_args()
    t0 = time.time()

    def log(m):
        print(f'[{time.time() - t0:7.1f}s] {m}', flush=True)

    model = CLIPModel.from_pretrained(args.model).cuda().eval()
    processor = CLIPImageProcessor.from_pretrained(args.model)
    log('clip loaded')

    for domain in DOMAINS:
        src = osp.join(args.feat_dir, f'{domain}.npz')
        out = osp.join(args.feat_dir, f'clip_{domain}.npz')
        if not osp.exists(src):
            log(f'skip {domain}: no DINOv2 features')
            continue
        if osp.exists(out):
            log(f'skip {domain}: already done')
            continue
        paths = [str(p) for p in np.load(src, allow_pickle=True)['paths']]
        loader = DataLoader(
            PathDataset(paths, processor),
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            shuffle=False)

        embs = []
        with torch.no_grad(), torch.autocast('cuda', dtype=torch.float16):
            for i, px in enumerate(loader):
                e = model.get_image_features(pixel_values=px.cuda(non_blocking=True))
                embs.append(e.float().cpu().numpy())
                if i % 40 == 0:
                    log(f'{domain} {i * args.batch_size}/{len(paths)}')
        embs = np.concatenate(embs).astype(np.float32)
        np.savez_compressed(out, emb=embs, paths=np.array(paths), domain=domain)
        log(f'saved {domain}: {embs.shape}')


if __name__ == '__main__':
    main()
