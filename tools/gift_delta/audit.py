"""Compare two final checkpoints on paired source images, crossing backbones and downstream detectors."""
from pathlib import Path
import os
import pickle
import subprocess
import time


def check_idle():
    def query(arg):
        return subprocess.check_output(['nvidia-smi', arg, '--format=csv,noheader,nounits'], text=True).splitlines()
    busy = set(query('--query-compute-apps=gpu_uuid'))
    for line in query('--query-gpu=index,uuid,memory.used,utilization.gpu'):
        idx, uid, mem, util = map(str.strip, line.split(','))
        if uid not in busy and int(util) == 0 and int(mem) < 200:
            return uid
    raise RuntimeError('No idle GPU')


import cv2
import numpy as np
import torch
from mmengine.config import Config
from mmengine.registry import init_default_scope
from mmdet.registry import MODELS
from mmdet.structures import DetDataSample
from torchvision.ops import box_convert
from gift_delta import appearance

root = Path(__file__).resolve().parents[2]
work = root / 'work_dirs'
gift = root.parent / 'GIFT'
cpu = os.environ.get('AUDIT_CPU') == '1'
device = 'cpu' if cpu else 'cuda'
out = work / 'gift_delta' / ('audit_cpu' if cpu else 'audit')
out.mkdir(exist_ok=True)
cv2.setNumThreads(1)
init_default_scope('mmdet')
torch.set_grad_enabled(False)
with (work / 'size_gift/gift_clean.pkl').open('rb') as f:
    dump = pickle.load(f)
items = sorted(zip(dump['paths'], dump['results']), key=lambda row: Path(row[0]).name)
ref = np.load(work / 'paired_ranking/gift.npy', mmap_mode='r')
assert ref.shape == (len(items), 3, 900, 11) and len(items) == 996
first = np.sort(np.random.default_rng(20261129).choice(len(items), 256, replace=False))
order = np.r_[first, np.setdiff1d(np.arange(len(items)), first)]
if cpu:
    # All images in the pre-existing clean-only cohort, no selection on new results.
    cases = np.loadtxt(work / 'gift_delta/defocus_cases.csv', delimiter=',', skiprows=1, dtype=int)
    order = np.unique(cases[:, 0])
    shard = int(os.environ.get('AUDIT_SHARD', '0'))
    shards = int(os.environ.get('AUDIT_SHARDS', '1'))
    order = order[shard::shards]
paths = [gift/'weights/gift_detr_dwd.pth', work/'gift_delta/delta_1gpu_acc1_bs2_12ep/epoch_12.pth']
models = []
for path in paths:
    cfg = Config.fromfile(str(gift/'configs/gift/gift_dinov2_dinohead_bs1x4_dwd.py'))
    net = MODELS.build(cfg.model)
    net.load_state_dict(torch.load(path, map_location='cpu')['state_dict'], strict=True)
    models.append(net.eval())
    print('Loaded', path, flush=True)
g, d = models
frozen = {k: v for k, v in g.backbone.state_dict().items()
          if k.split('.')[-1] not in ('alpha', 'beta', 'hra_u', 'diag_scale', 'gate')}
assert all(torch.equal(frozen[k], v) for k, v in d.backbone.state_dict().items() if k in frozen)
del frozen
if not cpu:
    os.environ['CUDA_VISIBLE_DEVICES'] = check_idle()
    for model in models:
        model.cuda()
print(device, len(order), flush=True)


def merge(layer):
    w = rot = layer.weight
    for u in torch.nn.functional.normalize(layer.hra_u, dim=1):
        v = u.unsqueeze(1)
        rot = rot - 2*v @ (v.T @ rot)
    tuned = w + layer.alpha*(layer.gate[:, None]*(rot-w))
    tuned = tuned + layer.beta*(layer.diag_scale[:, None]*w)
    layer.forward = lambda x: torch.nn.functional.linear(x, tuned if enabled else w, layer.bias)


def features(model, x, on=True):
    global enabled
    enabled = on
    return model.backbone.forward_features(x)


def maps(z):
    return [torch.nn.functional.interpolate(a, scale_factor=s, mode='bilinear', align_corners=False)
            if s != 1 else a for a, s in zip(z, (4, 2, 1, .5))]


def detect(model, z):
    inp = model.forward_transformer(model.neck(z), [sample])
    logits, boxes = model.bbox_head(**inp)
    b = box_convert(boxes[-1, 0], 'cxcywh', 'xyxy').clamp(0, 1)
    return torch.cat([b*scale, logits[-1, 0].sigmoid()], 1).cpu().numpy()


def energy(x):
    return x.square().mean()


def centered(x):
    return x-x.mean((2, 3), keepdim=True)


def describe(base, target, view, mask):
    diff = view-target
    norm = energy(target) + 1e-4 * energy(base)
    return torch.stack([(energy(target)/energy(base)).sqrt(), energy(diff)/norm,
                        energy(centered(target))/energy(target),
                        energy(centered(diff))/energy(centered(target)),
                        (diff.square()*mask).sum()/(target.square()*mask).sum().clamp_min(1e-8),
                        (diff.square()*(1-mask)).sum()/(target.square()*(1-mask)).sum().clamp_min(1e-8)])


for model in models:
    for block in model.backbone.blocks[8:]:
        for p in ('qkv', 'proj'):
            merge(getattr(block.attn, p))
start = time.time()
batch = 1 if cpu else 16
for offset in range(0, len(order), batch):
    file = out / f'part_{order[offset] if cpu else offset:04d}.npz'
    if file.exists():
        continue
    ids = order[offset:offset+batch]
    raw = np.empty((len(ids), 3, 6 if cpu else 4, 900, 11), np.float32)
    stats, errors = [], []
    for j, i in enumerate(ids):
        path = root / Path(items[i][0])
        for t, view in enumerate(('clean', 'low_contrast', 'defocus', 'train_appearance')):
            if t == 3:
                torch.manual_seed(1311+int(i))
                x = appearance(clean_x)
            else:
                im = cv2.imread(str(path.parents[3] / view / 'VOC2007/JPEGImages' / path.name))
                h, w = im.shape[:2]
                inp = torch.from_numpy(cv2.resize(im, (640, 640))).permute(2, 0, 1).contiguous()
                sample = DetDataSample(metainfo=dict(img_shape=(640, 640), ori_shape=(h, w), scale_factor=(640/w, 640/h)))
                data = g.data_preprocessor(dict(inputs=[inp], data_samples=[sample]), False)
                sample = data['data_samples'][0]
                scale = torch.tensor([w, h, w, h], device=device, dtype=torch.float32)
                x = data['inputs']
            base = features(g, x, False)
            tuned = [features(m, x) for m in models]
            delta = [[a-b for a, b in zip(z[1:], base[1:])] for z in tuned]
            if t == 0:
                clean_x, clean_base, teacher = x, base, delta
                boxes = torch.as_tensor(items[i][1][1]['bboxes'], device=device) / scale
                y, xx = torch.meshgrid(*([(torch.arange(40, device=device)+.5)/40]*2), indexing='ij')
                mask = ((xx[..., None] >= boxes[:, 0]) & (xx[..., None] < boxes[:, 2]) &
                        (y[..., None] >= boxes[:, 1]) & (y[..., None] < boxes[:, 3])).any(2).float()
                assert all(torch.equal(z[0], base[0]) for z in tuned)
            else:
                for a, b in zip(teacher, delta):
                    for f, u, v in zip(clean_base[1:], a, b):
                        stats.append(describe(f, u, v, mask))
            if t == 3:
                continue
            gm, dm = map(maps, tuned)
            if j == 0 and not cpu:
                err = np.abs(detect(g, gm) - ref[i, t]).max(axis=0)
                assert err[:4].max() < .002 and err[4:].max() < 1e-5, err
                errors.append(err)
            pairs = [(d, dm), (d, maps(base)), (g, dm), (d, gm)]
            if cpu:
                pairs.extend([(g, gm), (g, maps(base))])
            for k, (model, z) in enumerate(pairs):
                raw[j, t, k] = detect(model, z)
    metrics = torch.stack(stats).reshape(len(ids), 3, 2, 3, 6).cpu().numpy()
    assert np.isfinite(raw).all() and np.isfinite(metrics).all()
    np.savez(file.with_suffix('.tmp.npz'), idx=ids, raw=raw, metrics=metrics, errors=errors)
    (file.with_suffix('.tmp.npz')).replace(file)
    print(offset+len(ids), round(time.time()-start, 1), np.max(errors, initial=0.), flush=True)
