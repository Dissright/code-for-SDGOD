"""Trace GIFT's selected encoder proposals and final outputs on paired source views."""
import csv
import pickle
from pathlib import Path

from idle_gpu import pick_idle_gpu

if __name__ == "__main__":
    pick_idle_gpu()

import cv2
import numpy as np
import torch
from mmengine.config import Config
from mmengine.registry import init_default_scope
from mmengine.runner import load_checkpoint
from torchvision.ops import box_convert, box_iou

from mmdet.registry import MODELS
from mmdet.structures import DetDataSample
from probe import ROOT, OUT, GIFT, VIEWS, pair_boxes


@torch.no_grad()
def main():
    init_default_scope('mmdet')
    cv2.setNumThreads(1)
    cfg = Config.fromfile(str(GIFT / 'configs/gift/gift_dinov2_dinohead_bs1x4_dwd.py'))
    model = MODELS.build(cfg.model)
    load_checkpoint(model, str(GIFT/'weights/gift_detr_dwd.pth'), map_location='cpu', strict=True)
    model.cuda().eval()
    captured = {}
    pre_decoder = model.pre_decoder
    def capture(*args, **kwargs):
        dec, head = pre_decoder(*args, **kwargs)
        captured['proposals'] = box_convert(dec['reference_points'], 'cxcywh','xyxy')
        return dec, head
    model.pre_decoder = capture
    with (ROOT/'work_dirs/size_gift/gift_clean.pkl').open('rb') as f:
        d = pickle.load(f)
    rng = np.random.default_rng(20261129)
    selected = sorted(rng.choice(len(d['paths']),256,replace=False))
    rows = []
    for i in selected:
        clean = Path(d['paths'][i])
        if not clean.is_absolute():
            clean = ROOT/clean
        views = [cv2.imread(str(clean.parents[3]/v/'VOC2007/JPEGImages'/clean.name)) for v in VIEWS]
        h,w = views[0].shape[:2]
        ann = d['results'][i][1]
        fg, _, labels = pair_boxes(ann,w,h,rng)
        if not len(labels):
            continue
        samples = [DetDataSample(metainfo=dict(img_shape=(640,640),ori_shape=(h,w),scale_factor=(640/w,640/h))) for _ in views]
        inputs = [torch.from_numpy(cv2.resize(im,(640,640))).permute(2,0,1).contiguous() for im in views]
        gt = torch.as_tensor(fg,device='cuda')
        classes = torch.as_tensor(labels,device='cuda')
        for view, image, sample in zip(VIEWS,inputs,samples):
            out = model.test_step(dict(inputs=[image],data_samples=[sample]))[0]
            p = out.pred_instances
            proposals = captured['proposals'][0]*gt.new_tensor([w,h,w,h])
            enc = box_iou(gt,proposals).amax(1)
            iou = box_iou(gt,p.bboxes)
            same_class = p.labels[None,:] == classes[:,None]
            correct_iou = iou.masked_fill(~same_class,0)
            score = p.scores.expand_as(iou).masked_fill(correct_iou<0.5,0).amax(1)
            values = torch.stack([enc,iou.amax(1),correct_iou.amax(1),score],dim=1).cpu().numpy()
            for k,(label,vals) in enumerate(zip(labels,values)):
                rows.append((clean.stem,k,d['classes'][label],view,*vals.tolist()))
    with (OUT/'paired_detections.csv').open('w',newline='') as f:
        writer=csv.writer(f)
        writer.writerow(('image','pair','class','view','proposal_iou','final_iou','correct_iou','correct_score'))
        writer.writerows(rows)
    print('Rows',len(rows),flush=True)


if __name__ == '__main__':
    main()
