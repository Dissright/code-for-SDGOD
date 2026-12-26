"""Source-only rank-five controls for removing one GIFT output direction."""
import argparse
import pickle
import time

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from mmengine.config import Config
from mmengine.registry import init_default_scope
from mmdet.registry import MODELS
from mmdet.structures import DetDataSample
from torchvision.ops import box_convert

from axes import ROOT, WORK, OUT, ORDER, PILOT, axis

DEST = OUT/'controls'
SEEDS = (4131, 4132, 4133)
NAMES = [f'{kind}_{s}' for s in SEEDS for kind in ('matched', 'uniform')]


def unit(x):
    return x/np.linalg.norm(x, axis=-1, keepdims=True)


def draw(gram, target, seed):
    # A random unit vector and a separate draw conditioned on the deleted
    # squared Frobenius norm. Match without touching the held-out activations.
    rng = np.random.default_rng(seed)
    uniform = unit(rng.normal(size=6))
    candidates = unit(rng.normal(size=(32768, 6)))
    err = ((candidates @ gram)*candidates).sum(1)-target
    idx = abs(err).argmin()
    x = candidates[idx]
    val, vec = np.linalg.eigh(gram)
    end = vec[:, 0 if err[idx] > 0 else -1]
    if x @ end < 0:
        end = -end
    lo, hi = 0., 1.
    for _ in range(40):
        t = (lo+hi)/2
        y = unit((1-t)*x + t*end)
        if (y @ gram @ y - target)*err[idx] > 0:
            lo = t
        else:
            hi = t
    assert abs(y @ gram @ y-target) < 1e-9
    return y, uniform


def install(layer, p, u, mode):
    w = rot = layer.weight
    vectors = F.normalize(layer.hra_u, dim=1)
    for v in vectors:
        v = v[:, None]
        rot = rot - 2*v @ (v.T @ rot)
    update = layer.alpha*(layer.gate[:, None]*(rot-w))
    scale = layer.beta*(layer.diag_scale[:, None]*w)
    basis = torch.linalg.qr(layer.gate[:, None]*vectors.T).Q
    small = (basis.T @ update).cpu().double().numpy()
    gram = small @ small.T
    gram /= np.trace(gram)
    assert np.linalg.eigvalsh(gram).min() > 1e-7
    choices = [u]
    for seed in SEEDS:
        choices.extend(draw(gram, u @ gram @ u, [seed, p]))
    axes = np.stack(choices)
    shares = ((axes @ gram)*axes).sum(1)
    np.testing.assert_allclose(shares[1::2], shares[0], atol=1e-8)
    weights = [w+update+scale]
    for v in torch.as_tensor(axes, device=w.device, dtype=w.dtype):
        d = basis @ v[:, None]
        removed = d @ (d.T @ update)
        weights.append(w+(update-removed)+scale)
    layer.forward = lambda x: F.linear(x, weights[mode[0]], layer.bias)
    return axes, shares, gram


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--limit', type=int, default=len(ORDER)-PILOT)
    args = parser.parse_args()
    assert 0 < args.limit <= len(ORDER)-PILOT
    cv2.setNumThreads(1)
    init_default_scope('mmdet')
    gift = ROOT.parent/'GIFT'
    cfg = Config.fromfile(str(gift/'configs/gift/gift_dinov2_dinohead_bs1x4_dwd.py'))
    model = MODELS.build(cfg.model)
    model.load_state_dict(torch.load(gift/'weights/gift_detr_dwd.pth', map_location='cpu')['state_dict'], strict=True)
    model.eval().cuda()
    with (WORK/'size_gift/gift_clean.pkl').open('rb') as f:
        dump = pickle.load(f)
    paths = sorted(dump['paths'], key=lambda p: p.split('/')[-1])
    ref = np.load(WORK/'paired_ranking/gift.npy', mmap_mode='r')
    mode = [0]
    layers = [getattr(b.attn, key) for b in model.backbone.blocks[8:] for key in ('qkv', 'proj')]
    axes, shares, grams = map(np.stack, zip(*(install(layer, p, u, mode) for p, (layer, u) in enumerate(zip(layers, axis())))))
    assert axes.shape == (32, 7, 6)
    DEST.mkdir(exist_ok=True)
    manifest = DEST/'design.npz'
    if manifest.exists():
        with np.load(manifest) as old:
            np.testing.assert_array_equal(old['axes'], axes)
            np.testing.assert_array_equal(old['names'], ['common']+NAMES)
    else:
        np.savez(manifest, axes=axes, shares=shares, grams=grams, names=['common']+NAMES)
    print('removed norm fractions', shares.mean(0), 'memory GiB', torch.cuda.memory_allocated()/2**30, flush=True)
    start = time.monotonic()
    # Evaluate seed pairs in order. Share the exact frozen prefix within each pair.
    for pair in range(3):
        for j in range(0, args.limit, 16):
            dest = DEST/f'seed{SEEDS[pair]}_{j:04d}.npz'
            ids = ORDER[PILOT+j:PILOT+min(j+16, args.limit)]
            if dest.exists():
                with np.load(dest) as old:
                    if np.array_equal(old['idx'], ids):
                        continue
            with np.load(OUT/f'ablate_{j:04d}.npz') as orig:
                np.testing.assert_array_equal(orig['idx'][:len(ids)], ids)
                np.testing.assert_allclose(orig['checks'][:,0], shares[:,0], atol=1e-6)
                expected = orig['raw'][0, 1]
            raw = np.empty((len(ids), 2, 3, 900, 11), np.float32)
            errors = []
            for k, idx in enumerate(ids):
                path = ROOT/paths[idx]
                assert path.parents[2].name == 'clean'
                for t, view in enumerate(('clean', 'low_contrast', 'defocus')):
                    im = cv2.imread(str(path.parents[3]/view/'VOC2007/JPEGImages'/path.name))
                    h, w = im.shape[:2]
                    image = torch.from_numpy(cv2.resize(im, (640, 640))).permute(2, 0, 1).contiguous()
                    sample = DetDataSample(metainfo=dict(img_shape=(640, 640), ori_shape=(h, w), scale_factor=(640/w, 640/h)))
                    data = model.data_preprocessor(dict(inputs=[image], data_samples=[sample]), False)
                    scale = torch.tensor([w,h,w,h], device='cuda', dtype=torch.float32)
                    net = model.backbone
                    prefix = net.prepare_tokens_with_masks(data['inputs'])
                    for block in net.blocks[:8]:
                        prefix = block(prefix)
                    assert list(net.out_indices) == [7,11,15,23]
                    for m in ([0,1] if k == 0 else [])+[2+2*pair,3+2*pair]:
                        mode[0] = m
                        z = prefix
                        outs = [z]
                        for i in range(8,24):
                            z = net.blocks[i](z)
                            if i in net.out_indices:
                                outs.append(z)
                        maps = [x[:,1:].permute(0,2,1).reshape(1,1024,40,40).contiguous() for x in outs]
                        feats = [F.interpolate(x, scale_factor=s, mode='bilinear', align_corners=False) if s != 1 else x
                                 for x,s in zip(maps, (4,2,1,.5))]
                        inp = model.forward_transformer(model.neck(feats), data['data_samples'])
                        logits, boxes = model.bbox_head(**inp)
                        b = box_convert(boxes[-1,0], 'cxcywh', 'xyxy').clamp(0,1)
                        pred = torch.cat([b*scale, logits[-1,0].sigmoid()], 1).cpu().numpy()
                        if m < 2:
                            err = np.abs(pred-(ref[idx,t] if m == 0 else expected[t])).max(axis=0)
                            assert err[:4].max() < .002 and err[4:].max() < 1e-5, (j,m,t,err)
                            errors.append(err)
                        else:
                            raw[k, m%2, t] = pred
            assert np.isfinite(raw).all()
            tmp = dest.with_suffix('.tmp.npz')
            np.savez(tmp, idx=ids, raw=raw, errors=errors, seed=SEEDS[pair])
            tmp.replace(dest)
            print(SEEDS[pair], j+len(ids), round(time.monotonic()-start,1), np.max(errors), flush=True)


if __name__ == '__main__':
    main()
