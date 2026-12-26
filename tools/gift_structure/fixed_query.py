"""Replay all decoder spatial references and final boxes with crossed encoder memories."""
import fcntl
import os
import pickle
import time
from pathlib import Path
import cv2
import numpy as np
import torch
from mmengine.config import Config
from mmengine.registry import init_default_scope
from mmdet.registry import MODELS
from mmdet.structures import DetDataSample
from mmdet.models.layers.transformer.dino_layers import coordinate_to_encoding
from torchvision.ops import box_convert
from intervene import install
from calibrate import factors, REF, DEST as SOURCE
from structure import ROOT, GIFT, WORK, OUT, ORDER, MODES, VIEWS
from spaces import SPACES

DEST = OUT/'fixed_query'
NAMES = ('project', *SPACES)
PAIRS = [(r, m) for k in range(1,4) for r,m in [(0,k),(k,0)]]


def replay(model, dec, refs, memory):
    # Initial query, references and positional embeddings are fixed. Content may evolve.
    d = model.decoder
    q = dec['query']
    ratios = torch.cat([dec['valid_ratios']]*2, -1)[:, None]
    assert len(refs) == len(d.layers)+1 and dec.get('dn_mask') is None
    for i, layer in enumerate(d.layers):
        points = refs[i][:, :, None]*ratios
        pos = d.ref_point_head(coordinate_to_encoding(points[:, :, 0, :]))
        q = layer(q, query_pos=pos, value=memory, key_padding_mask=dec['memory_mask'],
                  self_attn_mask=None, spatial_shapes=dec['spatial_shapes'],
                  level_start_index=dec['level_start_index'], valid_ratios=dec['valid_ratios'],
                  reference_points=points)
    return model.bbox_head.cls_branches[len(d.layers)-1](d.norm(q))[0].sigmoid()


def run_view(model, state, path, expected, verify):
    im = cv2.imread(str(path))
    h,w = im.shape[:2]
    x = torch.from_numpy(cv2.resize(im,(640,640))).permute(2,0,1).contiguous()
    sample = DetDataSample(metainfo=dict(img_shape=(640,640),ori_shape=(h,w),scale_factor=(640/w,640/h)))
    batch = model.data_preprocessor(dict(inputs=[x],data_samples=[sample]),False)
    inputs, refs, errors = [], [], []
    for k, name in enumerate(NAMES):
        state.update(mode=name,norms=[])
        enc, dec = model.pre_transformer(model.extract_feat(batch['inputs']),batch['data_samples'])
        extra,_ = model.pre_decoder(**model.forward_encoder(**enc),batch_data_samples=batch['data_samples'])
        dec.update(extra)
        result = model.forward_decoder(**dec)
        scores, boxes = model.bbox_head(**result)
        b = box_convert(boxes[-1,0],'cxcywh','xyxy').clamp(0,1)
        prob = scores[-1,0].sigmoid()
        pred = torch.cat([b*b.new_tensor([w,h,w,h]),prob],1).cpu().numpy()
        err = np.abs(pred-expected[k]).max(0)
        assert err[:4].max()<.002 and err[4:].max()<1e-5, (name,path,err)
        inputs.append(dec)
        refs.append(result['references'])
        assert torch.equal(dec['query'],inputs[0]['query'])
        check = -1.
        if verify:
            check = (replay(model,dec,refs[k],dec['memory'])-prob).abs().max().item()
            assert check < 1e-5,check
        errors.append([err[:4].max(),err[4:].max(),check])
    return torch.stack([replay(model,inputs[r],refs[r],inputs[m]['memory'])
                        for r,m in PAIRS]).cpu().numpy(), errors


@torch.inference_mode()
def main():
    cv2.setNumThreads(1)
    init_default_scope('mmdet')
    model = MODELS.build(Config.fromfile(str(GIFT/'configs/gift/gift_dinov2_dinohead_bs1x4_dwd.py')).model)
    model.load_state_dict(torch.load(GIFT/'weights/gift_detr_dwd.pth',map_location='cpu')['state_dict'],strict=True)
    model.eval().cuda()
    state = dict(mask=None, factors=factors(), stats=[])
    layers = [getattr(b.attn,k) for b in model.backbone.blocks[8:] for k in ('qkv','proj')]
    for i, layer in enumerate(layers):
        install(layer,state,False,True,i)
    with (WORK/'size_gift/gift_clean.pkl').open('rb') as fp:
        paths = sorted(pickle.load(fp)['paths'],key=lambda x:Path(x).name)
    DEST.mkdir(exist_ok=True)
    print('ready',os.environ['CUDA_VISIBLE_DEVICES'],flush=True)
    start = time.monotonic()
    for j in range(REF,len(ORDER),8):
        target = DEST/f'part_{j:04d}.npz'
        with target.with_suffix('.lock').open('a') as lock:
            try:
                fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            except BlockingIOError:
                continue
            ids = ORDER[j:j+8]
            if target.exists():
                with np.load(target) as z:
                    np.testing.assert_array_equal(z['idx'],ids)
                    np.testing.assert_array_equal(z['pairs'],PAIRS)
                    np.testing.assert_array_equal(z['factors'],state['factors'])
                continue
            name = f'part_{j-j%16:04d}.npz'
            sl = slice(j%16,j%16+len(ids))
            with np.load(OUT/name) as a, np.load(SOURCE/name) as b:
                for d,modes in [(a,MODES),(b,SPACES)]:
                    np.testing.assert_array_equal(d['idx'][sl],ids)
                    np.testing.assert_array_equal(d['modes'],modes)
                np.testing.assert_array_equal(b['factors'],state['factors'])
                expected = np.concatenate([a['raw'][sl][:,[MODES.index('project')]],b['raw'][sl]],1)
            cross, err = [], []
            for p,idx in enumerate(ids):
                path = ROOT/paths[idx]
                assert path.parents[2].name=='clean'
                for t,view in enumerate(VIEWS):
                    im = path.parents[3]/view/'VOC2007/JPEGImages'/path.name
                    scores, errors = run_view(model,state,im,expected[p,:,t],p==0)
                    cross.append(scores)
                    err.append(errors)
            cross = np.stack(cross).reshape(len(ids),3,len(PAIRS),900,7)
            assert np.isfinite(cross).all()
            tmp = target.with_suffix('.tmp.npz')
            np.savez(tmp,idx=ids,pairs=PAIRS,names=NAMES,views=VIEWS,cross=cross,errors=err,factors=state['factors'])
            tmp.replace(target)
            print('saved',j,len(ids),'elapsed',round(time.monotonic()-start,1),'max errors',np.max(err,axis=(0,1)),flush=True)
    print('worker done',flush=True)


if __name__ == '__main__':
    main()
