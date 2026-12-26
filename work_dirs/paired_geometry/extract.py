"""Measure per-GT geometries on paired source views; cross clean/blur decoder memory and references."""
import argparse
import os
import pickle
import sys
from pathlib import Path

out = Path(__file__).resolve().parent
root = out.parents[1]
sys.path.insert(0, str(root/'work_dirs/size_gift/paired_probe'))
from idle_gpu import pick_idle_gpu
parser = argparse.ArgumentParser()
parser.add_argument('model',choices=('base','gift'))
name = parser.parse_args().model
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

views=('clean','low_contrast','defocus')
crosses=('clean_refs_blur_memory','blur_refs_clean_memory')


def xy(box,scale):
    return box_convert(box,'cxcywh','xyxy').clamp(0,1)*scale


def summarize(gt,raw_boxes,scale):
    boxes=[xy(box,scale) for box in raw_boxes]
    overlaps=[box_iou(gt,b) for b in boxes]
    winners=[o.argmax(1) for o in overlaps]
    indices=torch.arange(len(gt),device=gt.device)
    best=torch.stack([b[q] for b,q in zip(boxes,winners)],1)
    # B, L1,...,L6 share decoder slot indices within one view.
    fixed=torch.stack([torch.stack([o[indices,q] for o in overlaps[1:]],1)
                       for q in (winners[1],winners[-1])],1)
    return best.cpu().numpy(),fixed.cpu().numpy()


@torch.no_grad()
def main():
    cv2.setNumThreads(1)
    init_default_scope('mmdet')
    if name=='base':
        folder=root/'work_dirs/baseline_12ep'
        cfg=folder/'dinov2_freeze_dinohead_bs2x8_sdgod.py'
        ckpt=folder/'epoch_12.pth'
    else:
        folder=root.parent/'GIFT'
        cfg=folder/'configs/gift/gift_dinov2_dinohead_bs1x4_dwd.py'
        ckpt=folder/'weights/gift_detr_dwd.pth'
    model=MODELS.build(Config.fromfile(str(cfg)).model)
    load_checkpoint(model,str(ckpt),map_location='cpu',strict=True)
    model.cuda().eval()

    cache={}
    gen=model.gen_encoder_output_proposals
    decoder=model.forward_decoder
    def proposals(*args,**kwargs):
        memory,priors=gen(*args,**kwargs)
        cache['priors']=priors[0]
        return memory,priors
    def capture_decoder(**kwargs):
        cache['decoder']=kwargs
        return decoder(**kwargs)
    def capture_reg(module,args,result):
        cache['offsets']=result[0]
    def capture_head(module,args,result):
        cache['layers']=result[1][:,0]
    model.gen_encoder_output_proposals=proposals
    model.forward_decoder=capture_decoder
    model.bbox_head.reg_branches[-1].register_forward_hook(capture_reg)
    model.bbox_head.register_forward_hook(capture_head)

    with (root/'work_dirs/size_gift/gift_clean.pkl').open('rb') as f:
        dump=pickle.load(f)
    items=sorted(zip(dump['paths'],dump['results']),key=lambda x:Path(x[0]).name)
    replay=np.load(root/f'work_dirs/paired_ranking/{name}.npy',mmap_mode='r')
    geom,track,hybrid,ident,truth=[],[],[],[],[]
    fp=out/f'{name}_hybrids.partial.npy'
    predicted=np.lib.format.open_memmap(fp,mode='w+',dtype=np.float32,shape=(len(items),2,300,6))
    max_replay_error=0.
    for i,(path,(_,ann,_)) in enumerate(items):
        path=root/Path(path)
        gt=torch.as_tensor(ann['bboxes'],device='cuda')
        truth.extend(ann['bboxes'])
        ident.extend((i,g,int(cls)) for g,cls in enumerate(ann['labels']))
        per_view,per_track=[],[]
        for vi,view in enumerate(views):
            im=cv2.imread(str(path.parents[3]/view/'VOC2007/JPEGImages'/path.name))
            h,w=im.shape[:2]
            scale=gt.new_tensor([w,h,w,h])
            sample=DetDataSample(metainfo=dict(img_shape=(640,640),ori_shape=(h,w),scale_factor=(640/w,640/h)))
            x=torch.from_numpy(cv2.resize(im,(640,640))).permute(2,0,1).contiguous()
            model.test_step(dict(inputs=[x],data_samples=[sample]))
            priors=cache['priors']
            valid=torch.isfinite(priors).all(-1)
            dense=(priors[valid]+cache['offsets'][valid]).sigmoid()
            native=cache['decoder']
            best,fixed=summarize(gt,[dense,native['reference_points'][0],*cache['layers']],scale)
            per_view.append(best)
            per_track.append(fixed)
            # Check all 900 last-layer boxes against the independent run.
            current=xy(cache['layers'][-1],scale).cpu().numpy()
            err=np.abs(current-replay[i,vi,:,:4]).max()
            max_replay_error=max(err,max_replay_error)
            assert np.allclose(current,replay[i,vi,:,:4],atol=.02,rtol=1e-5),(i,vi,err)
            if view=='clean':
                clean_args=native
        geom.append(np.stack(per_view,1))
        track.append(np.stack(per_track,1))
        # Images have identical geometry and padding. Non-memory/reference inputs must agree.
        for key in clean_args:
            if key not in ('reference_points','memory'):
                a,b=clean_args[key],native[key]
                assert (a is None and b is None) or torch.equal(a,b),key
        cross_boxes=[]
        for j,(ref_args,mem_args) in enumerate(((clean_args,native),(native,clean_args))):
            dec=decoder(**dict(mem_args,reference_points=ref_args['reference_points']))
            pred=model.bbox_head.predict(**dec,batch_data_samples=[sample])[0]
            final=xy(cache['layers'][-1],scale)
            winner=box_iou(gt,final).argmax(1)
            cross_boxes.append(final[winner].cpu().numpy())
            predicted[i,j]=torch.cat((pred.bboxes,pred.scores[:,None],pred.labels[:,None]),1).cpu().numpy()
        hybrid.append(np.stack(cross_boxes,1))
        if (i+1)%200==0:
            print(name,i+1,len(items),'max replay px',max_replay_error,flush=True)
    predicted.flush()
    del predicted
    tmp=out/f'{name}.partial.npz'
    np.savez_compressed(tmp,gt=np.asarray(truth),id=np.asarray(ident),images=[Path(p).name for p,_ in items],
                        best=np.concatenate(geom),fixed=np.concatenate(track),hybrid=np.concatenate(hybrid),
                        max_replay_error=max_replay_error)
    os.replace(fp,out/f'{name}_hybrids.npy')
    os.replace(tmp,out/f'{name}.npz')
    print('complete',name,len(ident),'max replay px',max_replay_error,flush=True)

if __name__=='__main__':
    main()
