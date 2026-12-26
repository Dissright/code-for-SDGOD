"""Swap selected block-15 cells and replay the detector on the source-domain defocus pairs."""
import os
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
from mmengine.config import Config
from mmengine.registry import init_default_scope
from mmengine.runner import load_checkpoint
from torchvision.ops import box_convert,box_iou
from mmdet.registry import MODELS
from mmdet.structures import DetDataSample

from regions import out,root,samples


@torch.no_grad()
def main(name,shard):
    cv2.setNumThreads(1)
    init_default_scope('mmdet')
    if name=='gift':
        folder=root.parent/'GIFT'
        cfg=folder/'configs/gift/gift_dinov2_dinohead_bs1x4_dwd.py'
        ckpt=folder/'weights/gift_detr_dwd.pth'
    else:
        folder=root/'work_dirs/baseline_12ep'
        cfg=folder/'dinov2_freeze_dinohead_bs2x8_sdgod.py'
        ckpt=folder/'epoch_12.pth'
    model=MODELS.build(Config.fromfile(str(cfg)).model)
    load_checkpoint(model,str(ckpt),map_location='cpu',strict=True)
    model.cuda().eval()
    states={}
    def capture_head(module,args,result):
        states['boxes']=result[1][-1,0]
        states['scores']=result[0][-1,0].sigmoid()
    model.bbox_head.register_forward_hook(capture_head)
    data=np.load(out/'regions.npz')
    items=samples()
    indices=np.flatnonzero(data['index'][:,0].astype(int)%2==shard)
    idx=data['index'][indices]
    masks=data['masks'][indices]
    boxes=np.full((len(idx),4,4),np.nan,dtype='float32')
    detections=np.full((len(idx),4,300,6),np.nan,dtype='float32')
    readings=np.full((len(idx),4,3),np.nan,dtype='float32')
    with np.load(root/f'work_dirs/scale_swap/{name}_{shard}.npz') as prev:
        previous_ids={tuple(pair) for pair in prev['ids']}
    for num,i in enumerate(np.unique(idx[:,0].astype(int)),1):
        p,(_,ann,_)=items[i]
        path=root/Path(p)
        feature=[]
        for view in ('defocus','clean'):
            im=cv2.imread(str(path.parents[3]/view/'VOC2007/JPEGImages'/path.name))
            h,w=im.shape[:2]
            x=torch.from_numpy(cv2.resize(im,(640,640))).permute(2,0,1).contiguous()
            sample=DetDataSample(metainfo=dict(img_shape=(640,640),ori_shape=(h,w),scale_factor=(640/w,640/h)))
            batch=model.data_preprocessor(dict(inputs=[x],data_samples=[sample]),training=False)
            feature.append(model.extract_feat(batch['inputs']))
        assert feature[0][2].shape==(1,256,40,40)
        diff=(feature[1][2]-feature[0][2]).flatten(2)
        for row in np.flatnonzero(idx[:,0]==i):
            g,scheme,cls=idx[row,1:4].astype(int)
            gt=torch.as_tensor(ann['bboxes'][g:g+1],device='cuda')
            scale=gt.new_tensor([w,h,w,h])
            for j in range(4 if scheme==0 else 2):
                mask=torch.as_tensor(masks[row,j][masks[row,j]>=0],device='cuda')
                replacement=feature[0][2].clone()
                replacement.flatten(2)[:,:,mask]=feature[1][2].flatten(2)[:,:,mask]
                merged=(*feature[0][:2],replacement,feature[0][3])
                enc=model.forward_transformer(merged,batch['data_samples'])
                d=model.bbox_head.predict(**enc,batch_data_samples=batch['data_samples'])[0]
                q=box_convert(states['boxes'],'cxcywh','xyxy').clamp(0,1)*scale
                ov=box_iou(gt,q)[0]
                boxes[row,j]=q[ov.argmax()].cpu().numpy()
                detections[row,j]=torch.cat((d.bboxes,d.scores[:,None],d.labels[:,None]),1).cpu().numpy()
                readings[row,j]=torch.stack((diff[:,:,mask].square().mean().sqrt(),
                                             states['scores'][ov>=.5,cls].max() if (ov>=.5).any() else ov.new_tensor(0.),
                                             ov.max())).cpu().numpy()
            # Full-map positive-control endpoints are stored for these same images and annotations.
            assert (i,g) in previous_ids
        if num==1 or num%75==0:
            print(name,shard,num,flush=True)
    target=out/f'{name}_{shard}'
    np.savez_compressed(target.with_suffix('.partial.npz'),indices=indices,boxes=boxes,
                        detections=detections,readings=readings)
    os.replace(target.with_suffix('.partial.npz'),target.with_suffix('.npz'))
    print('done',name,shard,len(idx),flush=True)

if __name__=='__main__':
    main(sys.argv[1],int(sys.argv[2]))
