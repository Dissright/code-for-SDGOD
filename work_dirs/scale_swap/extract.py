"""Replay all subsets of clean/defocused neck features through the unchanged detector."""
import os
import pickle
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

out=Path(__file__).resolve().parent
root=out.parents[1]

@torch.no_grad()
def main(model_name,shard):
    cv2.setNumThreads(1)
    init_default_scope('mmdet')
    if model_name=='gift':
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
    with (root/'work_dirs/size_gift/gift_clean.pkl').open('rb') as f:
        dump=pickle.load(f)
    items=sorted(zip(dump['paths'],dump['results']),key=lambda item:Path(item[0]).name)
    indices=np.arange(shard,len(items),2)
    replay=np.load(root/f'work_dirs/paired_ranking/{model_name}.npy',mmap_mode='r')
    prefix=f'{model_name}_{shard}'
    fp=out/(prefix+'_pred.partial.npy')
    preds=np.lib.format.open_memmap(fp,mode='w+',dtype='float32',shape=(len(indices),16,300,6))
    states={}
    gen=model.gen_encoder_output_proposals
    def capture_gen(*args,**kwargs):
        memory,priors=gen(*args,**kwargs)
        states['priors']=priors[0]
        return memory,priors
    model.gen_encoder_output_proposals=capture_gen
    def cap_reg(module,args,result): states['offset']=result[0]
    def cap_head(module,args,result):
        states['boxes']=result[1][-1,0]
        states['scores']=result[0][-1,0].sigmoid()
    model.bbox_head.reg_branches[-1].register_forward_hook(cap_reg)
    model.bbox_head.register_forward_hook(cap_head)
    gt_ids,geometries=[],[]
    for j,i in enumerate(indices):
        p,(_,ann,_)=items[i]
        path=root/Path(p)
        gt=torch.as_tensor(ann['bboxes'],device='cuda')
        feature=[]
        for view in ('defocus','clean'):
            im=cv2.imread(str(path.parents[3]/view/'VOC2007/JPEGImages'/path.name))
            h,w=im.shape[:2]
            x=torch.from_numpy(cv2.resize(im,(640,640))).permute(2,0,1).contiguous()
            sample=DetDataSample(metainfo=dict(img_shape=(640,640),ori_shape=(h,w),scale_factor=(640/w,640/h)))
            data=model.data_preprocessor(dict(inputs=[x],data_samples=[sample]),training=False)
            feature.append(model.extract_feat(data['inputs']))
        shapes=[tuple(k.shape[1:]) for k in feature[0]]
        assert shapes==[(256,q,q) for q in (160,80,40,20)],shapes
        scale=gt.new_tensor([w,h,w,h])
        def xy(b):
            return box_convert(b,'cxcywh','xyxy').clamp(0,1)*scale
        best=[]
        for mask in range(16):
            mixed=tuple(feature[(mask>>k)&1][k] for k in range(4))
            dec=model.forward_transformer(mixed,data['data_samples'])
            d=model.bbox_head.predict(**dec,batch_data_samples=data['data_samples'])[0]
            preds[j,mask]=torch.cat((d.bboxes,d.scores[:,None],d.labels[:,None]),dim=-1).cpu().numpy()
            final=xy(states['boxes'])
            if mask in (0,15):
                ref=replay[i,2 if mask==0 else 0]
                assert np.allclose(final.cpu().numpy(),ref[:,:4],atol=.002,rtol=1e-5)
                assert np.allclose(states['scores'].cpu().numpy(),ref[:,4:],atol=1e-6)
            valid=states['priors'].isfinite().all(1)
            dense=xy((states['priors'][valid]+states['offset'][valid]).sigmoid())
            best.append(torch.stack([b[box_iou(gt,b).argmax(1)] for b in (dense,final)],1).cpu().numpy())
        gt_ids.extend((i,k) for k in range(len(gt)))
        geometries.append(np.stack(best,1))
        if (j+1)%100==0:
            print('processed',j+1,len(indices),flush=True)
    preds.flush()
    del preds
    tmp=out/(prefix+'.partial.npz')
    np.savez_compressed(tmp,idx=indices,ids=np.array(gt_ids),boxes=np.concatenate(geometries),shapes=shapes)
    os.replace(fp,out/(prefix+'_pred.npy'))
    os.replace(tmp,out/(prefix+'.npz'))
    print('done',model_name,shard,len(indices),len(gt_ids),flush=True)

if __name__=='__main__':
    main(sys.argv[1],int(sys.argv[2]))
