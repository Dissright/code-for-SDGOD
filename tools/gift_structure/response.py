"""Read four norm-matched updates on identical GIFT inputs. Never propagate a replacement."""
import pickle
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from mmengine.config import Config
from mmengine.registry import init_default_scope
from mmdet.registry import MODELS

from structure import WORK, OUT, GIFT, ORDER, decompose
from spaces import SPACES, alternatives
from probe import masks, VIEWS

DEST = OUT/'response'
NAMES = ('project',)+SPACES


def install(layer, index, ctx):
    w = rot = layer.weight
    vec = F.normalize(layer.hra_u, dim=1)
    for v in vec:
        v = v[:, None]
        rot = rot - 2*v @ (v.T @ rot)
    gate = layer.gate[:,None]
    delta = layer.alpha*(gate*(rot-w))
    full = w + delta + layer.beta*(layer.diag_scale[:,None]*w)
    historic = torch.linalg.qr(gate*vec.T).Q.T @ delta
    q, _ = decompose(layer.hra_u)
    small, stats = alternatives(layer,index,q,layer.alpha.double()*(gate.double()*q),q.T @ w.double(),compact=True)
    matrix = torch.cat([small[k] for k in NAMES])
    norms = matrix.view(4,6,-1).double().norm(dim=(1,2))
    torch.testing.assert_close(norms,norms[:1].expand_as(norms),atol=0,rtol=1e-6)

    def forward(x):
        assert x.shape == (1,1601,1024)
        patch = x[0,1:]
        z = F.linear(patch,matrix)
        energy = z.view(1600,4,6).square().sum(-1)
        ctx['grid'].append(energy.mean(0))
        if ctx['mask'] is not None:
            mask = ctx['mask']
            ctx['pool'].append((mask @ z).view(2,-1,4,6))
            ctx['token'].append(mask @ energy)
            ctx['history'].append(F.linear(mask @ patch,historic))
        return F.linear(x,full,layer.bias)
    layer.forward = forward
    return stats


@torch.inference_mode()
def main():
    DEST.mkdir(exist_ok=True)
    cv2.setNumThreads(1)
    init_default_scope('mmdet')
    cfg=Config.fromfile(str(GIFT/'configs/gift/gift_dinov2_dinohead_bs1x4_dwd.py'))
    model=MODELS.build(cfg.model)
    model.load_state_dict(torch.load(GIFT/'weights/gift_detr_dwd.pth',map_location='cpu')['state_dict'],strict=True)
    model.eval().cuda()
    with (WORK/'size_gift/gift_clean.pkl').open('rb') as f:
        dump=pickle.load(f)
    items=sorted(zip(dump['paths'],dump['results']),key=lambda t:Path(t[0]).name)
    ctx={}
    layers=[getattr(b.attn,k) for b in model.backbone.blocks[8:] for k in ('qkv','proj')]
    stats=np.stack([install(layer,i,ctx) for i,layer in enumerate(layers)])
    with np.load(OUT/'space/geometry.npz') as g:
        np.testing.assert_array_equal(g['modes'],SPACES)
        np.testing.assert_allclose(stats,g['stats'],rtol=1e-6,atol=1e-8)
    print('matched all 32 subspaces',flush=True)
    start=time.monotonic()
    errs=[]
    for j,i in enumerate(ORDER):
        path,(_,ann,_)=items[i]
        path=Path(path)
        assert path.parents[2].name=='clean'
        dest=DEST/f'img_{j:04d}.npz'
        if dest.exists():
            with np.load(dest) as f:
                assert f['idx']==i
                np.testing.assert_array_equal(f['names'],NAMES)
                np.testing.assert_array_equal(f['views'],VIEWS)
            continue
        with np.load(WORK/f'gift_contrast/img_{j:04d}.npz') as old:
            assert old['idx']==i
            np.testing.assert_array_equal(old['views'],VIEWS)
            keys=('grid','pool','token','history')
            buf={k:[] for k in keys}
            for t,view in enumerate(VIEWS):
                im=cv2.imread(str(path.parents[3]/view/'VOC2007/JPEGImages'/path.name))
                if t==0:
                    h,w=im.shape[:2]
                    mask,gt=masks(ann,w,h)
                    np.testing.assert_array_equal(gt,old['gt'])
                    ctx['mask']=mask.cuda() if len(gt) else None
                assert im.shape[:2]==(h,w)
                image=torch.from_numpy(cv2.resize(im,(640,640))).permute(2,0,1).contiguous()
                x=model.data_preprocessor(dict(inputs=[image]),False)['inputs']
                ctx.update({k:[] for k in keys})
                model.backbone.forward_features(x)
                for k in keys:
                    if ctx[k]:
                        assert len(ctx[k])==32
                        buf[k].append(torch.stack(ctx[k]))
            arrays={k:torch.stack(buf[k]).cpu().numpy() for k in keys if buf[k]}
            assert all(np.isfinite(z).all() for z in arrays.values())
            err=0.
            if len(gt):
                ref=old['coords'].swapaxes(0,1)
                err=np.linalg.norm(arrays.pop('history')-ref)/np.linalg.norm(ref)
                assert err<1e-5,err
            errs.append(err)
            tmp=dest.with_suffix('.tmp.npz')
            np.savez(tmp,idx=i,gt=gt,labels=ann['labels'][gt],boxes=ann['bboxes'][gt],
                     names=NAMES,views=VIEWS,err=err,**arrays)
            tmp.replace(dest)
        if j==0 or (j+1)%32==0 or j+1==len(ORDER):
            print(j+1,round(time.monotonic()-start,1),'max pooled error',max(errs),flush=True)


if __name__=='__main__':
    main()
