"""Paired, source-only patch pooling from the backbone through DINO encoder."""
import sys
import time
import pickle
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from mmengine.config import Config
from mmengine.registry import init_default_scope
from mmdet.registry import MODELS
from mmdet.structures import DetDataSample
from torchvision.ops import box_convert

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'gift_contrast'))
from axes import WORK, ROOT, ORDER, read
from probe import masks, VIEWS, GIFT

OUT = WORK/'gift_relations'


def install(layer, mode):
    w = r = layer.weight
    for v in F.normalize(layer.hra_u, dim=1):
        v = v[:, None]
        r = r - 2*v @ (v.T @ r)
    update = layer.alpha*(layer.gate[:, None]*(r-w))
    diag = layer.beta*(layer.diag_scale[:, None]*w)
    weights = [w, w+update+diag]
    layer.forward = lambda x: F.linear(x, weights[mode[0]], layer.bias)


def maps(xs):
    return [F.interpolate(x, scale_factor=s, mode='bilinear', align_corners=False) if s != 1 else x
            for x,s in zip(xs,(4,2,1,.5))]


def pool_levels(levels, mask):
    # Average the 4x4 or 2x2 subcells corresponding to each original patch.
    z = [F.interpolate(x, size=(40,40), mode='area' if x.size(-1)>=40 else 'nearest') for x in levels]
    return mask @ torch.cat(z,1)[0].flatten(1).T


@torch.inference_mode()
def main():
    cv2.setNumThreads(1)
    OUT.mkdir(exist_ok=True)
    init_default_scope('mmdet')
    cfg = Config.fromfile(str(GIFT/'configs/gift/gift_dinov2_dinohead_bs1x4_dwd.py'))
    model = MODELS.build(cfg.model)
    model.load_state_dict(torch.load(GIFT/'weights/gift_detr_dwd.pth', map_location='cpu')['state_dict'], strict=True)
    model.eval().cuda()
    net = model.backbone
    assert list(net.out_indices)==[7,11,15,23]
    mode = [0]
    for b in net.blocks[8:]:
        for p in ('qkv','proj'):
            install(getattr(b.attn,p),mode)
    with (WORK/'size_gift/gift_clean.pkl').open('rb') as f:
        dump = pickle.load(f)
    items = sorted(zip(dump['paths'],dump['results']),key=lambda x:Path(x[0]).name)
    ref = np.load(WORK/'paired_ranking/gift.npy',mmap_mode='r')
    lookup = {i:(p,k) for p in (WORK/'gift_transfer').glob('part_*.npz') for k,i in enumerate(np.load(p)['idx'])}
    start = time.monotonic()
    for j,idx in enumerate(ORDER):
        dest = OUT/f'roi_{j:04d}.npz'
        if dest.exists():
            continue
        path,(_,ann,_) = items[idx]
        path = ROOT/path
        assert path.parents[2].name == 'clean'
        data = read(j)
        if not len(data['gt']):
            continue
        checks, results = [], []
        for t,view in enumerate(VIEWS):
            im = cv2.imread(str(path.parents[3]/view/'VOC2007/JPEGImages'/path.name))
            h,w = im.shape[:2]
            if t==0:
                mask,gt = masks(ann,w,h)
                np.testing.assert_array_equal(gt,data['gt'])
                mask = mask.cuda()
                check = j%16==0
                if check:
                    p,k = lookup[idx]
                    with np.load(p) as f:
                        off = f['raw'][k,0]
            image = torch.from_numpy(cv2.resize(im,(640,640))).permute(2,0,1).contiguous()
            sample = DetDataSample(metainfo=dict(img_shape=(640,640), ori_shape=(h,w), scale_factor=(640/w,640/h)))
            batch = model.data_preprocessor(dict(inputs=[image], data_samples=[sample]),False)
            prefix = net.prepare_tokens_with_masks(batch['inputs'])
            for b in net.blocks[:8]:
                prefix = b(prefix)
            for m in range(2):
                mode[0] = m
                x = prefix
                outputs = [x]
                for i in range(8,24):
                    x = net.blocks[i](x)
                    if i in net.out_indices:
                        outputs.append(x)
                levels = [z[:,1:].transpose(1,2).reshape(1,1024,40,40).contiguous() for z in outputs]
                pooled = [mask @ z[0,1:] for z in outputs]
                neck = model.neck(maps(levels))
                enc_in,dec_in = model.pre_transformer(neck,batch['data_samples'])
                enc = model.forward_encoder(**enc_in)
                splits = enc['memory'].transpose(1,2).split([z.size(-1)**2 for z in neck],2)
                memory = [z.reshape_as(a) for z,a in zip(splits,neck)]
                pooled += [pool_levels(z,mask) for z in (neck,memory)]
                results.append(torch.stack(pooled))
                if check and t<3:
                    extra,head = model.pre_decoder(**enc,batch_data_samples=batch['data_samples'])
                    dec_in.update(extra)
                    head.update(model.forward_decoder(**dec_in))
                    logits,boxes = model.bbox_head(**head)
                    b = box_convert(boxes[-1,0],'cxcywh','xyxy').clamp(0,1)
                    pred = torch.cat([b*b.new_tensor([w,h,w,h]),logits[-1,0].sigmoid()],1).cpu().numpy()
                    err = np.abs(pred-(ref[idx,t] if m else off[t])).max(0)
                    assert err[:4].max()<.002 and err[4:].max()<1e-5,err
                    checks.append(err)
        z = torch.stack(results).reshape(4,2,6,2,len(gt),1024).half().cpu().numpy()
        assert np.isfinite(z).all() and np.array_equal(z[:,0,0],z[:,1,0])
        tmp = dest.with_suffix('.tmp.npz')
        np.savez(tmp, idx=idx,gt=gt,labels=data['labels'],boxes=ann['bboxes'][gt],views=VIEWS,z=z,checks=checks)
        tmp.replace(dest)
        if j%10==0 or check or j==995:
            print(j,idx,round(time.monotonic()-start,1),np.max(checks) if checks else '-',flush=True)
    print('complete',flush=True)


if __name__ == '__main__':
    main()
