"""Save the 900 decoder boxes and all class scores before output truncation."""
import argparse
import os
import pickle
import sys
from pathlib import Path

out = Path(__file__).resolve().parent
root = out.parents[1]
parser = argparse.ArgumentParser()
parser.add_argument('model',choices=['base','gift'])
name = parser.parse_args().model
sys.path.insert(0,str(root/'work_dirs/size_gift/paired_probe'))
from idle_gpu import pick_idle_gpu
pick_idle_gpu()

import cv2
import numpy as np
import torch
from mmengine.config import Config
from mmengine.registry import init_default_scope
from mmengine.runner import load_checkpoint
from torchvision.ops import box_convert
from mmdet.registry import MODELS
from mmdet.structures import DetDataSample

VIEWS=('clean','low_contrast','defocus')


@torch.no_grad()
def main():
    cv2.setNumThreads(1)
    init_default_scope('mmdet')
    if name=='base':
        folder=root/'work_dirs/baseline_12ep'
        config=folder/'dinov2_freeze_dinohead_bs2x8_sdgod.py'
        ckpt=folder/'epoch_12.pth'
    else:
        folder=root.parent/'GIFT'
        config=folder/'configs/gift/gift_dinov2_dinohead_bs1x4_dwd.py'
        ckpt=folder/'weights/gift_detr_dwd.pth'
    model=MODELS.build(Config.fromfile(str(config)).model)
    load_checkpoint(model,str(ckpt),map_location='cpu',strict=True)
    model.cuda().eval()
    capture={}
    def save_head(module,inputs,outputs):
        logits, boxes=outputs
        capture['scores']=logits[-1,0].sigmoid()
        capture['boxes']=box_convert(boxes[-1,0],'cxcywh','xyxy').clamp(0,1)
    model.bbox_head.register_forward_hook(save_head)
    with (root/'work_dirs/size_gift/gift_clean.pkl').open('rb') as f:
        d=pickle.load(f)
    paths=sorted(root/Path(p) for p in d['paths'])
    assert len(paths)==len(set(p.name for p in paths))==996
    partial=out/f'{name}.partial.npy'
    arr=np.lib.format.open_memmap(partial,mode='w+',dtype=np.float32,shape=(len(paths),len(VIEWS),900,11))
    for i,p in enumerate(paths):
        for vi,view in enumerate(VIEWS):
            im=cv2.imread(str(p.parents[3]/view/'VOC2007/JPEGImages'/p.name))
            h,w=im.shape[:2]
            x=torch.from_numpy(cv2.resize(im,(640,640))).permute(2,0,1).contiguous()
            sample=DetDataSample(metainfo=dict(img_shape=(640,640),ori_shape=(h,w),scale_factor=(640/w,640/h)))
            det=model.test_step(dict(inputs=[x],data_samples=[sample]))[0].pred_instances
            b=capture['boxes']*x.new_tensor([w,h,w,h],dtype=torch.float32,device='cuda')
            s=capture['scores']
            top,idx=s.flatten().topk(len(det.scores))
            assert torch.allclose(b[idx//7],det.bboxes,atol=.001)
            assert torch.equal(idx%7,det.labels) and torch.equal(top,det.scores)
            arr[i,vi]=torch.cat((b,s),dim=1).cpu().numpy()
        if (i+1)%200==0:
            print(name,i+1,len(paths),flush=True)
    arr.flush()
    del arr
    os.replace(partial,out/f'{name}.npy')
    print('complete',name,flush=True)
if __name__=='__main__':
    main()
