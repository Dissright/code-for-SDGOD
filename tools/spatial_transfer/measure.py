"""Clean-patch retrieval after translation and appearance changes. Inference only."""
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
from spec import (WORK,GIFT,OUT,ORDER,VIEWS,STEP,VERSION,SHIFTS,STAGES,METRICS,READS,DETECTION)


def install(layer,ctx):
    w=rot=layer.weight
    for u in F.normalize(layer.hra_u,dim=1):
        v=u[:,None]
        rot=rot-2*v@(v.T@rot)
    update=layer.alpha*(layer.gate[:,None]*(rot-w))
    diag=layer.beta*(layer.diag_scale[:,None]*w)
    weights=(w,w+update+diag)
    layer.forward=lambda x:F.linear(x,weights[ctx[0]],layer.bias)


def locations(ann,w,h,shift):
    # Pixel box edges in patch coordinates, including the last VOC pixel.
    boxes=(ann['bboxes']+[0,0,1,1])*np.tile([40/w,40/h],2)
    center=((boxes[:,:2]+boxes[:,2:])/2).astype(int)
    target=center+shift
    # Require a 1-patch margin on both grids, a real object patch center, and a
    # complete object in the translated view. The old position must be searchable.
    def inside(x):
        return ((x>=1)&(x<39)).all(1)
    valid=inside(center)&inside(target)&inside(center-shift)
    valid&=((center+.5>=boxes[:,:2])&(center+.5<boxes[:,2:])).all(1)
    valid&=((boxes[:,:2]+shift>=0)&(boxes[:,2:]+shift<=40)).all(1)
    valid&=((boxes[:,:2]>=0)&(boxes[:,2:]<=40)).all(1)
    gt=np.flatnonzero(valid)
    grid=np.indices((40,40))[::-1].reshape(2,-1).T
    common=grid[inside(grid)&inside(grid+shift)]
    other=(ann['labels'][gt,None]==ann['labels'][None,gt])&~np.eye(len(gt),dtype=bool)
    other&=np.max(abs(center[gt,None]-center[None,gt]),axis=-1)>1
    # Skip same-class distractors that intersect this target's box.
    other&=~((center[None,gt]+.5>=boxes[gt,None,:2])&(center[None,gt]+.5<boxes[gt,None,2:])).all(-1)
    return gt,(common,center[gt],boxes[gt],other)


def retrieve(ref,query,geometry,delta):
    common,ctr,boxes,other=geometry
    device=ref.device
    def index(p):
        return torch.as_tensor(p[:,1]*40+p[:,0],device=device)
    ai=index(common)
    bi=index(common+delta)
    a=ref[:,:,ai]
    b=query[:,:,bi]
    rc=torch.as_tensor(ctr,device=device)
    candidates=torch.as_tensor(common,device=device)
    target=torch.as_tensor(boxes,device=device)
    row=(rc[:,None,:]==candidates[None,:,:]).all(-1).long().argmax(1)
    old=((rc-torch.as_tensor(delta,device=device))[:,None,:]==candidates[None,:,:]).all(-1).long().argmax(1)
    peer=torch.as_tensor(other,device=device)
    result=[]
    for center in (False,True):
        x=a[:,:,row]
        y=b
        if center:
            x=x-a.mean(2,keepdim=True)
            y=y-b.mean(2,keepdim=True)
        scores=F.normalize(x,dim=-1)@F.normalize(y,dim=-1).transpose(-1,-2)
        best=scores.argmax(-1)
        pos=candidates[best]
        dist=(pos-rc).abs().amax(-1)
        hit=((pos+.5>=target[:,:2])&(pos+.5<target[:,2:])).all(-1)
        diag=scores.index_select(-1,row).diagonal(dim1=-2,dim2=-1)
        prev=scores.index_select(-1,old).diagonal(dim1=-2,dim2=-1)
        rival=scores.index_select(-1,row).masked_fill(~peer,-torch.inf).amax(-1)
        win=torch.where(peer.any(1),(diag>rival).float()+.5*(diag==rival),-1.)
        result.append(torch.stack([dist==0,dist<=1,hit,best==old,diag-prev,dist,win],-1))
    return torch.stack(result)


def detect(model,levels,sample,w,h):
    maps=[F.interpolate(x,scale_factor=s,mode='bilinear',align_corners=False) if s!=1 else x
          for x,s in zip(levels,(4,2,1,.5))]
    head=model.forward_transformer(model.neck(maps),sample)
    logits,boxes=model.bbox_head(**head)
    b=box_convert(boxes[-1,0],'cxcywh','xyxy').clamp(0,1)
    return torch.cat([b*b.new_tensor([w,h,w,h]),logits[-1,0].sigmoid()],1).cpu().numpy()


def diagnostics(pred,ann,gt,offset):
    boxes=pred[:,:4]-np.tile(offset,2)
    target=np.concatenate([ann['bboxes'],ann['bboxes_ignore']])
    labels=np.concatenate([ann['labels'],ann['labels_ignore']])
    wh=np.maximum(0,np.minimum(boxes[:,None,2:],target[None,:,2:])-np.maximum(boxes[:,None,:2],target[None,:,:2])+1)
    area=lambda x:(x[:,2:]-x[:,:2]+1).prod(1)
    ov=wh.prod(2)
    ov=ov/np.maximum(area(boxes)[:,None]+area(target)[None,:]-ov,1e-8)
    values=[]
    for g in gt:
        c=labels[g]
        same=np.flatnonzero(labels==c)
        mask=same[ov[:,same].argmax(1)]==g
        pool=pred[mask&(ov[:,g]>=.5),4:]
        values.append([ov[mask,g].max(initial=0),len(pool)>0,pool[:,c].max(initial=0),
                       len(pool)>0 and pool.argmax()%7==c])
    return np.asarray(values,dtype='float32')


def image(model,ctx,path,ann,shift,expected):
    assert path.parents[2].name=='clean'
    net=model.backbone
    raw=cv2.imread(str(path))
    h,w=raw.shape[:2]
    gt,geom=locations(ann,w,h,shift)
    if not len(gt):
        return None
    results,det,errors=[],[],[]
    for v,name in enumerate(VIEWS):
        im=raw if v==0 else cv2.imread(str(path.parents[3]/name/'VOC2007/JPEGImages'/path.name))
        assert im.shape==raw.shape
        x=torch.from_numpy(cv2.resize(im,(640,640))).permute(2,0,1).contiguous()
        sample=DetDataSample(metainfo=dict(img_shape=(640,640),ori_shape=(h,w),scale_factor=(640/w,640/h)))
        data=model.data_preprocessor(dict(inputs=[x],data_samples=[sample]),False)
        features=[]
        for moved in (0,1):
            delta=shift*moved
            dx,dy=(delta*16).tolist()
            img=data['inputs']
            if moved:
                img=F.pad(img,(64,64,64,64),mode='reflect')[:,:,64-dy:704-dy,64-dx:704-dx].contiguous()
            prefix=net.prepare_tokens_with_masks(img)
            for block in net.blocks[:8]:
                prefix=block(prefix)
            paths=[]
            for mode in range(2):
                ctx[0]=mode
                state=prefix
                levels=[state]
                for k in range(8,24):
                    state=net.blocks[k](state)
                    if k in net.out_indices:
                        levels.append(state)
                paths.append(torch.stack([z[0,1:] for z in levels]))
                maps=[z[:,1:].transpose(1,2).reshape(1,1024,40,40).contiguous() for z in levels]
                pred=detect(model,maps,data['data_samples'],w,h)
                if not moved and mode==1 and v<3:
                    err=abs(pred-expected[(0,2,1)[v]]).max(0)
                    assert err[:4].max()<.002 and err[4:].max()<1e-5,err
                    errors.append([err[:4].max(),err[4:].max()])
                det.append(diagnostics(pred,ann,gt,delta*[w/40,h/40]))
            pair=torch.stack(paths)
            if not moved and v==0:
                ref=pair
            features.append(retrieve(ref,pair,geom,delta))
        results.append(torch.stack(features))
    out=torch.stack(results).cpu().numpy()
    assert out.shape==(4,2,2,2,4,len(gt),7)
    np.testing.assert_array_equal(out[:,:,:,0,0],out[:,:,:,1,0])
    assert out[0,0,...,0].min()==1
    return (gt,ann['labels'][gt],np.moveaxis(out,5,0),
            np.stack(det).reshape(4,2,2,len(gt),4).transpose(3,0,1,2,4),np.array(errors))


@torch.inference_mode()
def main():
    cv2.setNumThreads(1)
    init_default_scope('mmdet')
    cfg=Config.fromfile(str(GIFT/'configs/gift/gift_dinov2_dinohead_bs1x4_dwd.py'))
    model=MODELS.build(cfg.model)
    model.load_state_dict(torch.load(GIFT/'weights/gift_detr_dwd.pth',map_location='cpu')['state_dict'],strict=True)
    model.eval().cuda()
    assert list(model.backbone.out_indices)==[7,11,15,23]
    ctx=[0]
    for block in model.backbone.blocks[8:]:
        for key in ('qkv','proj'):
            install(getattr(block.attn,key),ctx)
    with (WORK/'size_gift/gift_clean.pkl').open('rb') as fp:
        d=pickle.load(fp)
    items=sorted(zip(d['paths'],d['results']),key=lambda x:Path(x[0]).name)
    ref=np.load(WORK/'paired_ranking/gift.npy',mmap_mode='r')
    print('ready',os.environ['CUDA_VISIBLE_DEVICES'],flush=True)
    start=time.monotonic()
    for j in range(0,len(ORDER),STEP):
        target=OUT/f'part_{j:04d}.npz'
        with target.with_suffix('.lock').open('a') as lock:
            try: fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            except BlockingIOError: continue
            ids=ORDER[j:j+STEP]
            if target.exists():
                with np.load(target) as z:
                    np.testing.assert_array_equal(z['idx'],ids)
                    assert z['version']==VERSION
                continue
            rows=[]
            for i in ids:
                path,(_,ann,_)=items[i]
                a=image(model,ctx,Path(path),ann,SHIFTS[i],ref[i])
                if a is not None:
                    rows.append((np.full(len(a[0]),i),*a))
            owner,gt,labels,values,det,err=map(np.concatenate,zip(*rows))
            assert np.isfinite(values).all() and np.isfinite(det).all()
            tmp=target.with_suffix('.tmp.npz')
            np.savez(tmp,idx=ids,owner=owner,gt=gt,labels=labels,values=values,det=det,err=err,version=VERSION,
                     shifts=SHIFTS[ids],views=VIEWS,stages=STAGES,reads=READS,metrics=METRICS,detection=DETECTION)
            tmp.replace(target)
            print('saved',j,len(ids),len(gt),'elapsed',round(time.monotonic()-start,1),'error',err.max(),flush=True)
    print('worker done',flush=True)


if __name__=='__main__':
    main()
