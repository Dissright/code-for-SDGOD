"""Source-only pilot. Cross decoder references and memory for two matched interventions."""
import argparse
from pathlib import Path
import pickle
import time
import cv2
import numpy as np
import torch
from mmengine.config import Config
from mmengine.registry import init_default_scope
from mmdet.registry import MODELS
from mmdet.structures import DetDataSample
from torchvision.ops import box_convert
from extract import GIFT,ROOT,WORK,OUT,ORDER,VIEWS,install


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--end',type=int,default=128)
    parser.add_argument('--start',type=int,default=0)
    parser.add_argument('--cache',type=Path,default=OUT)
    args = parser.parse_args()
    end = args.end
    assert 0<=args.start<end and args.start%8==0
    args.cache.mkdir(exist_ok=True)
    assert 0<end<=996 and (end%8==0 or end==996)
    cv2.setNumThreads(1)
    init_default_scope('mmdet')
    model = MODELS.build(Config.fromfile(str(GIFT/'configs/gift/gift_dinov2_dinohead_bs1x4_dwd.py')).model)
    model.load_state_dict(torch.load(GIFT/'weights/gift_detr_dwd.pth',map_location='cpu')['state_dict'],strict=True)
    model.eval().cuda()
    mode = [0]
    for block in model.backbone.blocks[8:]:
        for k in ('qkv','proj'):
            install(getattr(block.attn,k),mode)
    with (WORK/'size_gift/gift_clean.pkl').open('rb') as f:
        paths = sorted(pickle.load(f)['paths'],key=lambda x:x.split('/')[-1])
    ref = np.load(WORK/'paired_ranking/gift.npy',mmap_mode='r')
    lookup = {i:(p,k) for p in (WORK/'gift_delta').glob('part_*.npz') for k,i in enumerate(np.load(p)['idx'])}
    start = time.monotonic()
    for j in range(args.start,end,8):
        dest = args.cache/f'cross_{j:04d}.npz'
        if dest.exists():
            continue
        ids = ORDER[j:j+8]
        results,errors = [],[]
        for idx in ids:
            path = ROOT/paths[idx]
            assert path.parents[2].name=='clean'
            p,k = lookup[idx]
            with np.load(p) as f:
                original = f['raw'][k]
            for t,view in enumerate(VIEWS[:3]):
                im = cv2.imread(str(path.parents[3]/view/'VOC2007/JPEGImages'/path.name))
                h,w = im.shape[:2]
                image = torch.from_numpy(cv2.resize(im,(640,640))).permute(2,0,1).contiguous()
                sample = DetDataSample(metainfo=dict(img_shape=(640,640),ori_shape=(h,w),scale_factor=(640/w,640/h)))
                batch = model.data_preprocessor(dict(inputs=[image],data_samples=[sample]),False)
                mode[0] = 0
                base = model.backbone(batch['inputs'])
                mode[0] = 1
                full = model.backbone(batch['inputs'])
                if t==0:
                    clean = base
                    delta = [a-b for a,b in zip(full,base)]
                    continue
                aligned,generic = [],[]
                for a,b,c,d in zip(full,base,clean,delta):
                    norm = (d-(a-b)).norm()/(c-b).norm().clamp_min(1e-8)
                    aligned.append(b+d)
                    generic.append(a+(c-b)*norm)
                inputs = []
                for feats in (full,aligned,generic):
                    enc,dec = model.pre_transformer(model.neck(feats),batch['data_samples'])
                    extra,_ = model.pre_decoder(**model.forward_encoder(**enc),batch_data_samples=batch['data_samples'])
                    dec.update(extra)
                    inputs.append(dec)
                # Reference source first, memory source second. 0=unaltered, 1=A, 2=B.
                for r,m in [(0,0),(1,1),(2,2),(1,2),(2,1),(0,1),(0,2)]:
                    d = dict(inputs[r],memory=inputs[m]['memory'])
                    assert torch.equal(d['query'],inputs[0]['query'])
                    logits,boxes = model.bbox_head(**model.forward_decoder(**d))
                    b = box_convert(boxes[-1,0],'cxcywh','xyxy').clamp(0,1)
                    pred = torch.cat([b*b.new_tensor([w,h,w,h]),logits[-1,0].sigmoid()],1).cpu().numpy()
                    if r==m:
                        expected = ref[idx,t] if not r else original[t-1,2*(r-1)]
                        err = np.abs(pred-expected).max(0)
                        assert err[:4].max()<.002 and err[4:].max()<1e-5,(idx,t,r,err)
                        errors.append(err)
                    results.append(pred)
        raw = np.asarray(results).reshape(len(ids),2,7,900,11)
        assert np.isfinite(raw).all()
        tmp = dest.with_suffix('.tmp.npz')
        np.savez(tmp,idx=ids,raw=raw,errors=errors)
        tmp.replace(dest)
        print(j+len(ids),round(time.monotonic()-start,1),np.max(errors),flush=True)


if __name__=='__main__':
    main()
