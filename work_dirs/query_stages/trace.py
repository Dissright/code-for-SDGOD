"""Trace the original DINO inference path. Run with the selected model's repo on PYTHONPATH."""
import argparse
import csv
import os
import pickle
import sys
from collections import defaultdict
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument('model', choices=['base','gift'])
args = parser.parse_args()
out = Path(__file__).resolve().parent
root = out.parents[1]
sys.path.insert(0,str(root/'work_dirs/size_gift/paired_probe'))
from idle_gpu import pick_idle_gpu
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


def install_trace(model):
    cache = {}
    gen = model.gen_encoder_output_proposals
    def capture_proposals(*pos, **kw):
        memory, proposals = gen(*pos, **kw)
        cache['priors'] = proposals[0]
        return memory, proposals
    model.gen_encoder_output_proposals = capture_proposals
    def hook(name):
        def save(module, inputs, output):
            cache[name] = output[0]
        return save
    head = model.bbox_head
    head.cls_branches[-1].register_forward_hook(hook('enc_cls'))
    head.reg_branches[-1].register_forward_hook(hook('enc_reg'))
    pre = model.pre_decoder
    def capture_selected(*pos, **kw):
        dec, head_inputs = pre(*pos, **kw)
        cache['selected'] = dec['reference_points'][0]
        return dec, head_inputs
    model.pre_decoder = capture_selected
    def capture_head(module, inputs, outputs):
        logits, boxes = outputs
        cache['logits'] = logits[-1,0]
        cache['dec_boxes'] = boxes[:,0]
    head.register_forward_hook(capture_head)
    return cache


def sample_images(split):
    with (root/f'work_dirs/size_gift/gift_{split}.pkl').open('rb') as f:
        d = pickle.load(f)
    domains = defaultdict(list)
    for path, (_, ann, _) in zip(d['paths'],d['results']):
        path = Path(path)
        domains[path.parents[2].name].append((path,ann))
    for domain,items in sorted(domains.items()):
        rng = np.random.default_rng(20261129)
        items.sort(key=lambda item:item[0].name)
        count = 256 if domain=='clean' else 160
        selected = sorted(rng.choice(len(items),count,replace=False))
        for idx in selected:
            path, ann = items[idx]
            path = root/path
            yield domain,path,ann
            if domain=='clean':
                for view in ('low_contrast','defocus'):
                    yield view,path.parents[3]/view/'VOC2007/JPEGImages'/path.name,ann


def measure(model, cache, path, ann):
    image = cv2.imread(str(path))
    h,w = image.shape[:2]
    sample = DetDataSample(metainfo=dict(img_shape=(640,640),ori_shape=(h,w),scale_factor=(640/w,640/h)))
    x = torch.from_numpy(cv2.resize(image,(640,640))).permute(2,0,1).contiguous()
    det = model.test_step(dict(inputs=[x],data_samples=[sample]))[0].pred_instances
    gt = torch.as_tensor(ann['bboxes'],device='cuda')
    cls = torch.as_tensor(ann['labels'],device='cuda')
    def xy(box):
        return box_convert(box,'cxcywh','xyxy').clamp(0,1)*gt.new_tensor([w,h,w,h])
    priors = cache['priors']
    valid = torch.isfinite(priors).all(-1)
    reg = (cache['enc_reg']+priors).sigmoid()
    scores = cache['enc_cls'].amax(-1)
    order = scores.argsort(descending=True,stable=True)
    native = scores.topk(len(cache['selected'])).indices
    assert torch.allclose(reg[native],cache['selected'])
    enc_iou = box_iou(gt,xy(reg[order])).masked_fill(~valid[order],0)
    good_enc = enc_iou >= .5
    first = good_enc.int().argmax(1)+1
    first = first.masked_fill(~good_enc.any(1),0)
    b = box_iou(gt,xy(cache['selected']))
    layers = [box_iou(gt,xy(box)) for box in cache['dec_boxes']]
    c = layers[-1]
    logits = cache['logits']
    flat = logits.sigmoid().flatten()
    keep = flat.topk(len(det.scores)).indices
    assert torch.allclose(xy(cache['dec_boxes'][-1])[keep//logits.shape[1]],det.bboxes,atol=.001)
    assert torch.equal(keep%logits.shape[1],det.labels)
    d = box_iou(gt,det.bboxes)
    same = det.labels.unsqueeze(0)==cls.unsqueeze(1)
    correct = d.masked_fill(~same,0)
    cls_scores = logits.sigmoid().T[cls]
    cls_valid = cls_scores.masked_fill(c<.5,-1)
    best_score,q = cls_valid.max(1)
    best_alt = logits[q].sigmoid().scatter(1,cls[:,None],-1).max(1).values
    rank = torch.stack([(flat>s).sum()+1 for s in best_score]).masked_fill(best_score<0,0)
    return torch.stack([enc_iou.amax(1),first,b.amax(1),b.argmax(1),*[y.amax(1) for y in layers],
                        d.amax(1),correct.amax(1),rank,best_score,best_alt.masked_fill(best_score<0,-1),
                        logits[q].argmax(1).masked_fill(best_score<0,-1)],1).cpu().numpy()


@torch.no_grad()
def main():
    model_name = args.model
    if model_name=='base':
        folder = root/'work_dirs/baseline_12ep'
        config,checkpoint = folder/'dinov2_freeze_dinohead_bs2x8_sdgod.py',folder/'epoch_12.pth'
    else:
        folder = root.parent/'GIFT'
        config = folder/'configs/gift/gift_dinov2_dinohead_bs1x4_dwd.py'
        checkpoint = folder/'weights/gift_detr_dwd.pth'
    init_default_scope('mmdet')
    cv2.setNumThreads(1)
    model = MODELS.build(Config.fromfile(str(config)).model)
    load_checkpoint(model,str(checkpoint),map_location='cpu',strict=True)
    model.cuda().eval()
    cache = install_trace(model)
    file = out/f'{model_name}_objects.csv'
    temp = file.with_suffix('.partial')
    with temp.open('w',newline='') as f:
        writer=csv.writer(f)
        writer.writerow(['domain','image','gt','label','size','A','first_rank','B','best_b_query',
                         *['L'+str(l) for l in range(1,7)],'D_any','D_class','class_rank','true_score','other_score','top_label'])
        for split in ('clean','fdn','ns'):
            count=0
            for domain,path,ann in sample_images(split):
                count+=1
                if len(ann['labels']):
                    values = measure(model,cache,path,ann)
                    for idx,(label,box,v) in enumerate(zip(ann['labels'],ann['bboxes'],values)):
                        size = np.sqrt((box[2:]-box[:2]+1).prod())
                        writer.writerow([domain,path.name,idx,label,round(float(size),4),*v.tolist()])
                if count%250==0:
                    print(model_name,split,count,flush=True)
            f.flush()
            print(model_name,split,'done',count,flush=True)
    os.replace(temp,file)
if __name__=='__main__':
    main()
