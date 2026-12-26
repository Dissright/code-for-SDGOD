"""Replace the rotation in all adapters. Recheck historical predictions and feature coordinates."""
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

from structure import GIFT, ROOT, WORK, ORDER, OUT, MODES, VIEWS, GAINS, decompose
from probe import masks
from spaces import SPACES, alternatives


def install(layer, state, gain=False, space=False, index=0):
    w = rot = layer.weight
    vectors = F.normalize(layer.hra_u, dim=1)
    for v in vectors:
        v = v[:, None]
        rot = rot - 2*v @ (v.T @ rot)
    gate = layer.gate[:, None]
    update = layer.alpha*(gate*(rot-w))
    scale = layer.beta*(layer.diag_scale[:, None]*w)
    weights = {'full': w+update+scale}
    basis = torch.linalg.qr(gate*vectors.T).Q
    q, mats = decompose(layer.hra_u)
    left = layer.alpha.double()*(gate.double()*q)
    right = q.T @ w.double()
    small = basis.double().T @ left
    inv = torch.linalg.inv(small @ mats['full'])
    err = (left @ (mats['full'] @ right)-update).norm()/update.norm()
    assert err < 1e-4, err
    maps = []
    for key in MODES:
        if not gain and not space:
            weights[key] = w+(left @ (mats[key] @ right)).float()+scale
        maps.append(small @ mats[key] @ inv)
    if gain:
        for key, factor in GAINS.items():
            weights[key] = w+(layer.alpha*factor)*(gate*(rot-w))+scale
    if space:
        calibrated = 'factors' in state
        updates, info = alternatives(layer, index, q, left, right, compact='both' if calibrated else False)
        state['stats'].append(info)
        if calibrated:
            small_weights = {}
            for m,key in enumerate(('project',)+SPACES):
                factor = float(state['factors'][index,m])
                delta, compact = updates[key]
                updates[key] = delta*factor
                small_weights[key] = compact*factor
        for key, delta in updates.items():
            weights[key] = w+delta+scale
    coords = basis.T @ update

    def forward(x):
        if 'factors' in state:
            activation = F.linear(x[0,1:],small_weights[state['mode']])
            state['norms'].append(activation.square().sum(-1).mean())
        if state['mask'] is not None:
            pooled = state['mask'] @ x[0, 1:]
            state['coords'].append(F.linear(pooled, coords))
            state['direct'].append(F.linear(pooled, (small @ mats['sym'] @ right).float()))
        return F.linear(x, weights[state['mode']], layer.bias)
    layer.forward = forward
    return torch.stack(maps), err


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    group = parser.add_mutually_exclusive_group()
    group.add_argument('--gain', action='store_true')
    group.add_argument('--space', action='store_true')
    group.add_argument('--calibrated', action='store_true')
    args = parser.parse_args()
    gain, space = args.gain, args.space or args.calibrated
    modes = tuple(GAINS) if gain else MODES
    dest = OUT/'gain' if gain else OUT
    if space:
        modes, dest = SPACES, OUT/'space'
    first = 0
    if args.calibrated:
        from calibrate import factors, REF
        first, dest = REF, OUT/'calibrated'
    dest.mkdir(exist_ok=True)
    cv2.setNumThreads(1)
    init_default_scope('mmdet')
    cfg = Config.fromfile(str(GIFT/'configs/gift/gift_dinov2_dinohead_bs1x4_dwd.py'))
    model = MODELS.build(cfg.model)
    model.load_state_dict(torch.load(GIFT/'weights/gift_detr_dwd.pth', map_location='cpu')['state_dict'], strict=True)
    model.eval().cuda()
    with (WORK/'size_gift/gift_clean.pkl').open('rb') as f:
        dump = pickle.load(f)
    items = sorted(zip(dump['paths'], dump['results']), key=lambda t: t[0].split('/')[-1])
    ref = np.load(WORK/'paired_ranking/gift.npy', mmap_mode='r')
    assert ref.shape == (len(items), 3, 900, 11)
    state = {'stats': []}
    if args.calibrated:
        state['factors'] = factors()
        print('fixed factors min/max', state['factors'].min(0), state['factors'].max(0), flush=True)
    layers = [getattr(b.attn, key) for b in model.backbone.blocks[8:] for key in ('qkv', 'proj')]
    maps, errs = zip(*(install(layer, state, gain, space, i) for i, layer in enumerate(layers)))
    if space:
        stats = np.stack(state['stats'])
        assert stats.shape == (32, len(modes), 5) and np.isfinite(stats).all()
        np.savez(dest/'geometry.npz', stats=stats, modes=modes)
        print('max norm error, mean overlap', stats[:,:,2].max(), stats[:,:,3].mean(0), flush=True)
    maps = torch.stack(maps).cpu().numpy()
    print('max reconstruction error', torch.stack(errs).max().item(), flush=True)
    start = time.monotonic()
    for j in range(first, len(ORDER), 16):
        file = dest/f'part_{j:04d}.npz'
        ids = ORDER[j:j+16]
        if file.exists():
            with np.load(file) as prev:
                np.testing.assert_array_equal(prev['idx'], ids)
                np.testing.assert_array_equal(prev['modes'], modes)
                np.testing.assert_allclose(prev['maps'], maps, atol=1e-6)
                if args.calibrated:
                    np.testing.assert_array_equal(prev['factors'],state['factors'])
            continue
        raw = np.empty((len(ids), len(modes), 3, 900, 11), np.float32)
        errors, checks = [], []
        energy = np.full((len(ids),3,len(modes)+1,32),np.nan,dtype=np.float32)
        if space:
            with np.load(OUT/file.name) as old:
                np.testing.assert_array_equal(old['idx'], ids)
                np.testing.assert_array_equal(old['modes'], MODES)
                reference = old['raw'][0, MODES.index('project')]
        for k, idx in enumerate(ids):
            path, (_, ann, _) = items[idx]
            path = ROOT/path
            assert path.parents[2].name == 'clean'
            for t, view in enumerate(VIEWS):
                im = cv2.imread(str(path.parents[3]/view/'VOC2007/JPEGImages'/path.name))
                h, w = im.shape[:2]
                image = torch.from_numpy(cv2.resize(im, (640, 640))).permute(2, 0, 1).contiguous()
                sample = DetDataSample(metainfo=dict(img_shape=(640, 640), ori_shape=(h, w), scale_factor=(640/w, 640/h)))
                data = model.data_preprocessor(dict(inputs=[image], data_samples=[sample]), False)
                scale = torch.tensor([w, h, w, h], device='cuda', dtype=torch.float32)
                check_mode = 'project' if space else 'full'
                for mode in ((check_mode,)+modes if k == 0 else modes):
                    state.update(mode=mode, mask=None, coords=[], direct=[], norms=[])
                    if mode == 'full':
                        mask, gt = masks(ann, w, h)
                        if len(gt):
                            state['mask'] = mask.cuda()
                    z = model.extract_feat(data['inputs'])
                    if args.calibrated:
                        p = ('project',*SPACES).index(mode)
                        energy[k,t,p] = torch.stack(state['norms']).cpu().numpy()
                    inp = model.forward_transformer(z, data['data_samples'])
                    logits, boxes = model.bbox_head(**inp)
                    b = box_convert(boxes[-1, 0], 'cxcywh', 'xyxy').clamp(0, 1)
                    pred = torch.cat([b*scale, logits[-1, 0].sigmoid()], 1).cpu().numpy()
                    if mode != check_mode:
                        raw[k, modes.index(mode), t] = pred
                        continue
                    err = np.abs(pred-(reference[t] if space else ref[idx, t])).max(axis=0)
                    assert err[:4].max() < .002 and err[4:].max() < 1e-5, err
                    errors.append(err)
                    if not space and len(gt):
                        with np.load(WORK/f'gift_contrast/img_{j:04d}.npz') as cached:
                            assert cached['idx'] == idx and np.array_equal(cached['gt'], gt)
                            old = cached['coords'][:, t]
                        coords = torch.stack(state['coords']).cpu().numpy()
                        direct = torch.stack(state['direct']).cpu().numpy()
                        approx = np.einsum('lij,labj->labi', maps[:, 0], old)
                        checks.append([np.linalg.norm(old-coords)/np.linalg.norm(coords),
                                       np.linalg.norm(approx-direct)/np.linalg.norm(direct)])
        assert np.isfinite(raw).all()
        tmp = file.with_suffix('.tmp.npz')
        extra = dict(energy=energy,factors=state['factors']) if args.calibrated else {}
        np.savez(tmp, idx=ids, raw=raw, errors=errors, checks=np.reshape(checks,(-1,2)), maps=maps, modes=modes, **extra)
        tmp.replace(file)
        print(j+len(ids), round(time.monotonic()-start, 1), np.max(errors), np.max(checks,initial=0), flush=True)


if __name__ == '__main__':
    main()
