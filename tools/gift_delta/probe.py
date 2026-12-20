"""Source-only feature interventions. Requires the paired_ranking source cache."""
import pickle
import sys
import time
from pathlib import Path

root = Path(__file__).resolve().parents[2]
work = root / 'work_dirs'
sys.path.insert(0, str(work / 'size_gift/paired_probe'))
from idle_gpu import pick_idle_gpu
pick_idle_gpu()

import cv2
import numpy as np
import torch
from torchvision.ops import box_convert
from mmengine.config import Config
from mmengine.registry import init_default_scope
from mmengine.runner import load_checkpoint
from mmdet.registry import MODELS
from mmdet.structures import DetDataSample

out = work / 'gift_delta'
out.mkdir(exist_ok=True)
gift = root.parent / 'GIFT'
cv2.setNumThreads(1)
init_default_scope('mmdet')
torch.set_grad_enabled(False)
model = MODELS.build(Config.fromfile(str(gift / 'configs/gift/gift_dinov2_dinohead_bs1x4_dwd.py')).model)
load_checkpoint(model, str(gift / 'weights/gift_detr_dwd.pth'), map_location='cpu', strict=True)
model.cuda().eval()
with (work / 'size_gift/gift_clean.pkl').open('rb') as f:
    dump = pickle.load(f)
items = sorted(zip(dump['paths'], dump['results']), key=lambda row: Path(row[0]).name)
ref = np.load(work / 'paired_ranking/gift.npy', mmap_mode='r')
assert ref.shape == (len(items), 3, 900, 11) and len(items) == 996
first = np.sort(np.random.default_rng(20261129).choice(len(items), 256, replace=False))
order = np.r_[first, np.setdiff1d(np.arange(len(items)), first)]


def cache_weights(layer):
    w = rotated = layer.weight
    for u in torch.nn.functional.normalize(layer.hra_u, dim=1):
        v = u.unsqueeze(1)
        rotated = rotated - 2*v @ (v.T @ rotated)
    full = w + layer.alpha*(layer.gate[:, None]*(rotated-w))
    full = full + layer.beta*(layer.diag_scale[:, None]*w)
    layer.forward = lambda x: torch.nn.functional.linear(x, full if enabled else w, layer.bias)


for block in model.backbone.blocks[8:]:
    for proj in ('qkv', 'proj'):
        cache_weights(getattr(block.attn, proj))


def capture(module, inputs, outputs):
    logits, boxes = outputs
    capture.s = logits[-1, 0].sigmoid()
    capture.b = box_convert(boxes[-1, 0], 'cxcywh', 'xyxy').clamp(0, 1)


model.bbox_head.register_forward_hook(capture)


def detect(features, sample, scale):
    inputs = model.forward_transformer(model.neck(features), [sample])
    model.bbox_head(**inputs)
    return torch.cat([capture.b*scale, capture.s], dim=1).cpu().numpy()


def features(x, on):
    global enabled
    enabled = on
    return model.backbone(x)


start = time.time()
for offset in range(0, len(items), 16):
    file = out / f'part_{offset:04d}.npz'
    if file.exists():
        continue
    ids = order[offset:offset+16]
    raw = np.empty((len(ids), 2, 3, 900, 11), np.float32)
    ratios, errors = [], []
    for j, i in enumerate(ids):
        path = root / Path(items[i][0])
        for t, view in enumerate(('clean', 'low_contrast', 'defocus')):
            im = cv2.imread(str(path.parents[3] / view / 'VOC2007/JPEGImages' / path.name))
            h, w = im.shape[:2]
            x = torch.from_numpy(cv2.resize(im, (640, 640))).permute(2, 0, 1).contiguous()
            sample = DetDataSample(metainfo=dict(img_shape=(640, 640), ori_shape=(h, w), scale_factor=(640/w, 640/h)))
            data = model.data_preprocessor(dict(inputs=[x], data_samples=[sample]), False)
            sample = data['data_samples'][0]
            scale = torch.tensor([w, h, w, h], device='cuda', dtype=torch.float32)
            base = features(data['inputs'], False)
            full = features(data['inputs'], True)
            if j == 0:
                err = np.abs(detect(full, sample, scale) - ref[i, t]).max(axis=0)
                assert err[:4].max() < .002 and err[4:].max() < 1e-5, err
                errors.append(err)
            if t == 0:
                clean_base = base
                clean_delta = [a-b for a, b in zip(full, base)]
                continue
            # Matched controls preserve each map's intervention norm.
            aligned, shifted, generic = [], [], []
            for a, b, c, d in zip(full, base, clean_base, clean_delta):
                change = d - (a-b)
                diff = c-b
                ratio = change.norm() / diff.norm().clamp_min(1e-8)
                ratios.append(ratio)
                aligned.append(b+d)
                shifted.append(a+change.roll((a.size(2)//2, a.size(3)//2), (2, 3)))
                generic.append(a+diff*ratio)
            for k, maps in enumerate((aligned, shifted, generic)):
                raw[j, t-1, k] = detect(maps, sample, scale)
    assert np.isfinite(raw).all()
    ratio = torch.stack(ratios).reshape(len(ids), 2, 4).cpu().numpy()
    assert (ratio[:, :, 0] == 0).all()
    np.savez(out / 'partial.npz', idx=ids, raw=raw, errors=errors, ratio=ratio)
    (out / 'partial.npz').replace(file)
    print(offset+len(ids), round(time.time()-start, 1), np.max(errors), flush=True)
