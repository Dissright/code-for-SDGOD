"""Frozen-checkpoint intervention on one interpolation kernel at a time."""
import os
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from mmengine.config import Config
from mmengine.registry import init_default_scope
from mmengine.runner import load_checkpoint
from torchvision.ops import box_convert, box_iou

from mmdet.registry import MODELS
from mmdet.structures import DetDataSample
from spec import OUT, ROOT, VIEWS, CONDITIONS, load_sample


def pyramid(tokens, condition):
    a, b, c, d = tokens
    def up(value, factor, mode):
        if mode == 'nearest-exact':
            return F.interpolate(value, scale_factor=factor, mode=mode)
        return F.interpolate(value, scale_factor=factor, mode=mode, align_corners=False)
    mode_a = {'nearest7': 'nearest-exact', 'bicubic7': 'bicubic',
              'bicubic_both': 'bicubic'}.get(condition, 'bilinear')
    mode_b = 'bicubic' if condition in ('bicubic11', 'bicubic_both') else 'bilinear'
    return (up(a, 4, mode_a), up(b, 2, mode_b), c,
            F.interpolate(d, scale_factor=.5, mode='bilinear', align_corners=False,
                          antialias=condition == 'antialias23'))


@torch.no_grad()
def main(name, shard):
    cv2.setNumThreads(1)
    init_default_scope('mmdet')
    if name == 'gift':
        folder = ROOT.parent/'GIFT'
        cfg = folder/'configs/gift/gift_dinov2_dinohead_bs1x4_dwd.py'
        ckpt = folder/'weights/gift_detr_dwd.pth'
    else:
        folder = ROOT/'work_dirs/baseline_12ep'
        cfg = folder/'dinov2_freeze_dinohead_bs2x8_sdgod.py'
        ckpt = folder/'epoch_12.pth'
    model = MODELS.build(Config.fromfile(str(cfg)).model)
    load_checkpoint(model, str(ckpt), map_location='cpu', strict=True)
    model.cuda().eval()
    cache = {}
    def capture(_, args, result):
        cache['boxes'] = result[1][-1, 0]
        cache['scores'] = result[0][-1, 0].sigmoid()
    model.bbox_head.register_forward_hook(capture)
    items, indices = load_sample()
    indices = indices[shard::2]
    prior = np.load(ROOT/f'work_dirs/paired_ranking/{name}.npy', mmap_mode='r')
    preds = np.empty((len(indices),len(VIEWS),len(CONDITIONS),300,6),np.float32)
    geometry, gt_ids = [], []
    max_error = 0.
    for j,i in enumerate(indices):
        path, (_, ann, _) = items[i]
        path = ROOT/Path(path)
        gt = torch.as_tensor(ann['bboxes'], device='cuda')
        gt_ids.extend((i,k) for k in range(len(gt)))
        geoms = []
        for vi,view in enumerate(VIEWS):
            im = cv2.imread(str(path.parents[3]/view/'VOC2007/JPEGImages'/path.name))
            h,w = im.shape[:2]
            x = torch.from_numpy(cv2.resize(im,(640,640))).permute(2,0,1).contiguous()
            sample = DetDataSample(metainfo=dict(img_shape=(640,640),ori_shape=(h,w),
                                                 scale_factor=(640/w,640/h)))
            data = model.data_preprocessor(dict(inputs=[x],data_samples=[sample]),training=False)
            features = model.backbone.forward_features(data['inputs'])
            assert all(f.shape == (1,1024,40,40) for f in features)
            sc = gt.new_tensor([w,h,w,h])
            results = []
            for k,condition in enumerate(CONDITIONS):
                feat = model.neck(pyramid(features,condition))
                args = model.forward_transformer(feat,data['data_samples'])
                det = model.bbox_head.predict(**args,batch_data_samples=data['data_samples'])[0]
                boxes = box_convert(cache['boxes'],'cxcywh','xyxy').clamp(0,1)*sc
                if k == 0 and view != 'jpeg':
                    expected = prior[i,0 if view=='clean' else 2]
                    arr = torch.cat((boxes,cache['scores']),dim=1).cpu().numpy()
                    max_error=max(max_error,float(np.abs(arr-expected).max()))
                    np.testing.assert_allclose(arr,expected,atol=.002,rtol=1e-5)
                preds[j,vi,k] = torch.cat((det.bboxes,det.scores[:,None],det.labels[:,None]),dim=1).cpu().numpy()
                ov = box_iou(gt,boxes)
                results.append(boxes[ov.argmax(1)].cpu().numpy())
            geoms.append(np.stack(results,1))
        geometry.append(np.stack(geoms,1))
        if (j+1)%32 == 0:
            print(name,shard,j+1,len(indices),'max replay error',max_error,flush=True)
    target = OUT/f'{name}_{shard}'
    temp = target.with_suffix('.partial.npz')
    np.savez_compressed(temp, indices=indices, ids=np.array(gt_ids), geometry=np.concatenate(geometry),
                        dets=preds,max_replay_error=max_error)
    os.replace(temp,target.with_suffix('.npz'))


if __name__=='__main__':
    main(sys.argv[1],int(sys.argv[2]))
