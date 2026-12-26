"""Decompose only the rotation branch. Both conditions keep the scale and bias."""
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


def install(layer, u, mode):
    w = rot = layer.weight
    vectors = F.normalize(layer.hra_u, dim=1)
    for v in vectors:
        v = v[:, None]
        rot = rot - 2*v @ (v.T @ rot)
    update = layer.alpha*(layer.gate[:, None]*(rot-w))
    scale = layer.beta*(layer.diag_scale[:, None]*w)
    basis = torch.linalg.qr(layer.gate[:, None]*vectors.T).Q
    direction = basis @ u[:, None]
    shared = direction @ (direction.T @ update)
    rest = update-shared
    weights = [w+shared+scale, w+rest+scale, w+update+scale]
    layer.forward = lambda x: F.linear(x, weights[mode[0]], layer.bias)
    norm = update.square().sum()
    return torch.stack([shared.square().sum()/norm, (shared*rest).sum()/norm])


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--limit', type=int, default=len(ORDER)-PILOT)
    args = parser.parse_args()
    assert 1 <= args.limit <= len(ORDER)-PILOT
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
    assert ref.shape == (len(paths), 3, 900, 11)
    mode = [0]
    layers = [getattr(b.attn, key) for b in model.backbone.blocks[8:] for key in ('qkv', 'proj')]
    directions = torch.tensor(axis(), dtype=torch.float32, device='cuda')
    checks = torch.stack([install(layer, u, mode) for layer, u in zip(layers, directions)]).cpu().numpy()
    assert checks.shape == (32, 2) and abs(checks[:, 1]).max() < 1e-5
    print('weight share, max nonorthogonality', checks[:, 0].mean(), abs(checks[:, 1]).max(), flush=True)
    start = time.monotonic()
    for j in range(0, args.limit, 16):
        file = OUT/f'ablate_{j:04d}.npz'
        ids = ORDER[PILOT+j:PILOT+min(j+16, args.limit)]
        if file.exists():
            with np.load(file) as prev:
                if np.array_equal(prev['idx'], ids):
                    continue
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
                scale = torch.tensor([w, h, w, h], device='cuda', dtype=torch.float32)
                for m in ([2, 0, 1] if k == 0 else [0, 1]):
                    mode[0] = m
                    z = model.extract_feat(data['inputs'])
                    inp = model.forward_transformer(z, data['data_samples'])
                    logits, boxes = model.bbox_head(**inp)
                    b = box_convert(boxes[-1, 0], 'cxcywh', 'xyxy').clamp(0, 1)
                    pred = torch.cat([b*scale, logits[-1, 0].sigmoid()], 1).cpu().numpy()
                    if m == 2:
                        err = np.abs(pred-ref[idx, t]).max(axis=0)
                        assert err[:4].max() < .002 and err[4:].max() < 1e-5, err
                        errors.append(err)
                    else:
                        raw[k, m, t] = pred
        assert np.isfinite(raw).all()
        tmp = file.with_suffix('.tmp.npz')
        np.savez(tmp, idx=ids, raw=raw, errors=errors, checks=checks, axes=directions.cpu().numpy())
        tmp.replace(file)
        print(j+len(ids), round(time.monotonic()-start, 1), np.max(errors), flush=True)


if __name__ == '__main__':
    main()
