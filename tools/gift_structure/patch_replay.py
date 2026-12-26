"""Source-only paired patch intervention in the public checkpoint. No optimizer."""
import fcntl
import os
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
from mmdet.structures import DetDataSample
from torchvision.ops import box_convert
from fixed_query import replay
from structure import WORK, GIFT, ROOT, VIEWS, ORDER, OUT
from patch_spec import DEST, FIRST, STEP, MODES, VERSION, validate


def norm(x):
    return x.norm(dim=-1,keepdim=True)


def install(layer, index, ctx):
    w = rot = layer.weight
    vectors = F.normalize(layer.hra_u,dim=1)
    for u in vectors:
        v = u[:,None]
        rot = rot - 2*v @ (v.T @ rot)
    gate = layer.gate[:,None]
    delta = layer.alpha*(gate*(rot-w))
    scale = layer.beta*(layer.diag_scale[:,None]*w)
    full = w+delta+scale
    basis = torch.linalg.qr(gate*vectors.T).Q
    compact = basis.T @ delta
    err = (basis @ compact-delta).norm()/delta.norm()
    assert err < 1e-4

    def forward(x):
        assert x.shape == (1,1601,1024)
        y = F.linear(x,full,layer.bias)
        patches = x[0,1:]
        z = F.linear(patches,compact)
        mode = ctx['mode']
        if mode == 'clean':
            ctx['clean'][index] = (z,patches.clone())
            return y
        a,orig = ctx['clean'][index]
        if mode == 'native':
            diff = a-z
            d = norm(diff)
            # Shift the entire clean-minus-corrupted field by half a grid on both axes.
            shifted = torch.roll(diff.reshape(40,40,6),(20,20),(0,1)).reshape_as(diff)
            # The scale branch uses the same unmodified GIFT layer inputs. Match the
            # six-dimensional change at each token, keeping the actual scale direction.
            sc = F.linear(orig-patches,scale)
            matched = F.normalize(sc,dim=-1)*d
            ctx['cache'][index] = (z,shifted,matched)
            stats = [norm(a).square().mean(),norm(z).square().mean(),d.square().mean(),
                     (norm(a)-norm(z)).square().mean(),(norm(matched)-d).abs().max(),
                     F.cosine_similarity(a,z,dim=-1).mean(),norm(sc).square().mean(),
                     (norm(a)<1e-10).sum(),(norm(z)<1e-10).sum()]
            ctx['stats'].append(torch.stack(stats))
            return y
        b,shifted,matched = ctx['cache'][index]
        # Replace only patch contributions. CLS and the native full-rank paths stay live.
        if mode == 'length':
            target = F.normalize(b,dim=-1)*norm(a)
        elif mode == 'direction':
            target = F.normalize(a,dim=-1)*norm(b)
        elif mode == 'both':
            target = a
        elif mode == 'shift':
            target = b+shifted
        elif mode in ('self','scale'):
            target = b
        else:
            raise ValueError(mode)
        y[0,1:] += F.linear(target-z,basis)
        if mode == 'scale':
            y[0,1:] += matched
        return y
    layer.forward = forward
    return float(err)


def prepare(model,path):
    image = cv2.imread(str(path))
    h,w = image.shape[:2]
    x = torch.from_numpy(cv2.resize(image,(640,640))).permute(2,0,1).contiguous()
    sample = DetDataSample(metainfo=dict(img_shape=(640,640),ori_shape=(h,w),scale_factor=(640/w,640/h)))
    return model.data_preprocessor(dict(inputs=[x],data_samples=[sample]),False), (w,h,w,h)


def detect(model,data,size,fixed=None):
    enc,dec = model.pre_transformer(model.extract_feat(data['inputs']),data['data_samples'])
    extra,_ = model.pre_decoder(**model.forward_encoder(**enc),batch_data_samples=data['data_samples'])
    dec.update(extra)
    output = model.forward_decoder(**dec)
    logits,boxes = model.bbox_head(**output)
    b = box_convert(boxes[-1,0],'cxcywh','xyxy').clamp(0,1)
    pred = torch.cat([b*b.new_tensor(size),logits[-1,0].sigmoid()],1)
    if fixed is None:
        return pred,(dec,output['references'])
    return pred,replay(model,*fixed,dec['memory'])


def check(pred,ref):
    diff = np.abs(pred.cpu().numpy()-ref).max(0)
    assert diff[:4].max()<.002 and diff[4:].max()<1e-5, diff
    return [diff[:4].max(),diff[4:].max()]


def image_run(model,ctx,path,reference,verify):
    assert path.parents[2].name=='clean'
    ctx.update(mode='clean',clean={},cache={})
    data,size = prepare(model,path)
    base,_ = detect(model,data,size)
    errors = [check(base,reference[0])]
    outputs,stats,self_checks = [],[],[]
    for j,view in enumerate(VIEWS[1:],1):
        ctx.update(mode='native',stats=[],cache={})
        data,shape = prepare(model,path.parents[3]/view/'VOC2007/JPEGImages'/path.name)
        assert size==shape
        base,fixed = detect(model,data,size)
        errors.append(check(base,reference[j]))
        assert len(ctx['cache'])==len(ctx['clean'])==len(ctx['stats'])==32
        stats.append(torch.stack(ctx['stats']))
        if verify:
            ctx['mode']='self'
            pred,score = detect(model,data,size,fixed)
            err = check(pred,reference[j])
            err.append(float((score-base[:,4:]).abs().max()))
            assert err[-1]<1e-5,err
            self_checks.append(err)
        views=[]
        for mode in MODES:
            ctx['mode']=mode
            pred,score = detect(model,data,size,fixed)
            views.append(torch.cat([pred,score],1))
        outputs.append(torch.stack(views))
    return torch.stack(outputs).cpu().numpy(),torch.stack(stats).cpu().numpy(),errors,self_checks


@torch.inference_mode()
def main():
    cv2.setNumThreads(1)
    init_default_scope('mmdet')
    model = MODELS.build(Config.fromfile(str(GIFT/'configs/gift/gift_dinov2_dinohead_bs1x4_dwd.py')).model)
    model.load_state_dict(torch.load(GIFT/'weights/gift_detr_dwd.pth',map_location='cpu')['state_dict'],strict=True)
    model.eval().cuda()
    ctx={}
    layers = [getattr(b.attn,k) for b in model.backbone.blocks[8:] for k in ('qkv','proj')]
    reconstruction = [install(layer,i,ctx) for i,layer in enumerate(layers)]
    with (WORK/'size_gift/gift_clean.pkl').open('rb') as fp:
        paths = sorted(pickle.load(fp)['paths'],key=lambda x:Path(x).name)
    ref=np.load(WORK/'paired_ranking/gift.npy',mmap_mode='r')
    print('ready',os.environ['CUDA_VISIBLE_DEVICES'],'relative reconstruction error',max(reconstruction),flush=True)
    start=time.monotonic()
    for j in range(FIRST,len(ORDER),STEP):
        target=DEST/f'part_{j:04d}.npz'
        with target.with_suffix('.lock').open('a') as lock:
            try:
                fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            except BlockingIOError:
                continue
            ids=ORDER[j:j+STEP]
            if target.exists():
                with np.load(target) as z:
                    validate(z,ids)
                continue
            result=[image_run(model,ctx,ROOT/paths[i],ref[i],p==0) for p,i in enumerate(ids)]
            raw,stats,errors=map(np.stack,zip(*(row[:3] for row in result)))
            checks=np.array(result[0][3])
            assert np.isfinite(raw).all() and np.isfinite(stats).all()
            assert stats[...,4].max()<1e-4 and stats[...,7:].max()==0
            tmp=target.with_suffix('.tmp.npz')
            np.savez(tmp,idx=ids,version=VERSION,views=VIEWS[1:],modes=MODES,raw=raw,stats=stats,
                     errors=errors,checks=checks,reconstruction=reconstruction)
            tmp.replace(target)
            print('saved',j,len(ids),'elapsed',round(time.monotonic()-start,1),'errors',errors.max(),checks.max(),flush=True)
    print('worker done',flush=True)


if __name__=='__main__':
    main()
