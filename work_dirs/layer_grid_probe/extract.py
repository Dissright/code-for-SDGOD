"""Probe native-grid geometry, then transfer aligned restoration residuals across detector branches."""
import os
import sys
import xml.etree.ElementTree as ET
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
from spec import OUT, ROOT, BLOCKS, SLOTS, CLASSES, CONDITIONS, load_sample


def load_model(name):
    init_default_scope('mmdet')
    if name=='gift':
        folder=ROOT.parent/'GIFT'
        config=folder/'configs/gift/gift_dinov2_dinohead_bs1x4_dwd.py'
        ckpt=folder/'weights/gift_detr_dwd.pth'
    else:
        folder=ROOT/'work_dirs/baseline_12ep'
        config=folder/'dinov2_freeze_dinohead_bs2x8_sdgod.py'
        ckpt=folder/'epoch_12.pth'
    model=MODELS.build(Config.fromfile(str(config)).model)
    load_checkpoint(model,str(ckpt),map_location='cpu',strict=True)
    return model.cuda().eval()


def features(model,path):
    img=cv2.imread(str(path))
    if img is None:
        raise FileNotFoundError(path)
    h,w=img.shape[:2]
    x=torch.from_numpy(cv2.resize(img,(640,640))).permute(2,0,1).contiguous()
    sample=DetDataSample(metainfo=dict(img_shape=(640,640),ori_shape=(h,w),scale_factor=(640/w,640/h)))
    data=model.data_preprocessor(dict(inputs=[x],data_samples=[sample]),training=False)
    levels=model.backbone.forward_features(data['inputs'])
    assert all(z.shape==(1,1024,40,40) for z in levels)
    return tuple(z[0].flatten(1).T.contiguous() for z in levels), data['data_samples'], (w,h)


def centers_and_targets(gt,w,h):
    positions=gt/gt.new_tensor([w,h,w,h])*40
    center=(positions[:,:2]+positions[:,2:])/2
    cell=center.floor().clamp(0,39).long()
    wh=(positions[:,2:]-positions[:,:2]).clamp_min(.05)
    return cell[:,1]*40+cell[:,0],torch.cat((center-cell-.5,wh.log()),1)


def ridge(x,y,alpha):
    xmean=x.mean(0)
    ymean=y.mean(0)
    scale=x.std(0,unbiased=False).clamp_min(1e-4)
    xx=(x-xmean)/scale
    cov=xx.T@xx/len(xx)
    cov.diagonal().add_(alpha)
    linear=torch.linalg.solve(cov,(xx.T@(y-ymean))/len(xx))/scale[:,None]
    return linear,ymean-xmean@linear


def xml_boxes(path):
    boxes=[]
    labels=[]
    for obj in ET.parse(path).getroot().findall('object'):
        cls=obj.findtext('name')
        if cls not in CLASSES or int(obj.findtext('difficult','0')):
            continue
        b=[int(float(obj.findtext(f'bndbox/{x}')))-1 for x in ('xmin','ymin','xmax','ymax')]
        if min(b[2]-b[0],b[3]-b[1])>=32:
            boxes.append(b)
            labels.append(CLASSES.index(cls))
    return boxes,labels


def save(name,**data):
    dst=OUT/f'{name}.npz'
    tmp=dst.with_suffix('.partial.npz')
    np.savez_compressed(tmp,**data)
    os.replace(tmp,dst)


def fit(model,name):
    source=ROOT/'data/daytime_sunny/VOC2007'
    ids=(source/'ImageSets/Main/train.txt').read_text().splitlines()
    rng=np.random.default_rng(20261201)
    train_idx=rng.choice(len(ids),192,replace=False)
    train_ids=[ids[i] for i in train_idx]
    sample,holdout=load_sample()
    assert set(train_ids).isdisjoint({Path(sample[i][0]).stem for i in holdout})
    tokens=[[] for _ in BLOCKS]
    obj=[[] for _ in BLOCKS]
    targets=[]
    obj_labels=[]
    for at,i in enumerate(train_ids,1):
        gt,cls=xml_boxes(source/f'Annotations/{i}.xml')
        feats,_,(w,h)=features(model,source/f'JPEGImages/{i}.jpg')
        picked=rng.choice(1600,128,replace=False)
        if gt:
            centers,y=centers_and_targets(torch.tensor(gt,dtype=torch.float32,device='cuda'),w,h)
            targets.append(y)
            obj_labels.extend(cls)
        for d,r in enumerate(SLOTS):
            tokens[d].append(feats[r][picked])
            if gt:
                obj[d].append(feats[r][centers])
        if at%64==0: print('fit feature images',name,at,flush=True)
    tokens=[torch.cat(x) for x in tokens]
    labels=F.one_hot(torch.as_tensor(obj_labels,device='cuda'),len(CLASSES)).float()
    targets=torch.cat((torch.cat(targets),labels),1)
    probes=[ridge(torch.cat(z),targets,.1) for z in obj]
    maps=[ridge(src,dst,.03) for i,src in enumerate(tokens) for j,dst in enumerate(tokens) if i!=j]
    save(name+'_fit',maps=torch.stack([m[0] for m in maps]).cpu().numpy(),
         map_bias=torch.stack([m[1] for m in maps]).cpu().numpy(),
         probes=torch.stack([m[0] for m in probes]).cpu().numpy(),
         probe_bias=torch.stack([m[1] for m in probes]).cpu().numpy(),
         image_ids=train_ids,fit_instances=len(labels))
    print('finished fit',name,len(labels),flush=True)


def pyramid(raw):
    maps=[z.T.reshape(1,1024,40,40).contiguous() for z in raw]
    return tuple(x if s==1 else F.interpolate(x,scale_factor=s,mode='bilinear',align_corners=False)
                 for x,s in zip(maps,(4,2,1,.5)))


def evaluate(model,name,shard):
    fit_data=np.load(OUT/f'{name}_fit.npz')
    mapping=torch.as_tensor(fit_data['maps'],device='cuda')
    bias=torch.as_tensor(fit_data['map_bias'],device='cuda')
    probes=torch.as_tensor(fit_data['probes'],device='cuda')
    p_bias=torch.as_tensor(fit_data['probe_bias'],device='cuda')
    mapping_index={(d,r):k for k,(d,r) in enumerate((i,j) for i in range(3) for j in range(3) if i!=j)}
    examples,idx=load_sample()
    idx=idx[shard::2]
    orig=np.load(ROOT/f'work_dirs/paired_ranking/{name}.npy',mmap_mode='r')
    predictions=np.empty((len(idx),len(CONDITIONS),300,6),np.float32)
    all_geom=[];probe_values=[];pts=[];indices=[];alignment=[]
    states={}
    def hook(module,args,result):
        states['logits']=result[0][-1,0].sigmoid()
        states['boxes']=result[1][-1,0]
    model.bbox_head.register_forward_hook(hook)
    for j,i in enumerate(idx):
        p,(_,ann,_)=examples[i]
        path=ROOT/Path(p)
        clean,_,shape=features(model,path)
        blur,data,shape_blur=features(model,path.parents[3]/'defocus/VOC2007/JPEGImages'/path.name)
        assert shape==shape_blur
        gt=torch.as_tensor(ann['bboxes'],device='cuda')
        obj,gt_y=centers_and_targets(gt,*shape)
        pts.append(gt_y.cpu().numpy())
        indices.extend((i,k) for k in range(len(gt)))
        probe_values.append(torch.stack([torch.stack([f[s][obj]@probes[k]+p_bias[k]
                              for k,s in enumerate(SLOTS)],1) for f in (clean,blur)],1).cpu().numpy())
        native={r:clean[s]-blur[s] for r,s in enumerate(SLOTS)}
        residual={}
        fit_quality=[]
        for d,s in enumerate(SLOTS):
            for r,t in enumerate(SLOTS):
                if d==r:
                    residual[d,r]=native[r]
                    fit_quality.append([0.,0.,1.,1.])
                    continue
                k=mapping_index[d,r]
                delta=native[d]@mapping[k]
                residual[d,r]=delta
                ce=(clean[s]@mapping[k]+bias[k]-clean[t]).square().mean()
                cv=(clean[t]-clean[t].mean(0)).square().mean()
                rr=(delta-native[r]).square().mean()
                rv=native[r].square().mean()
                fit_quality.append([float(ce),float(cv),float(rr/rv),float(delta.square().mean()/rv)])
        alignment.append(fit_quality)
        pf=pyramid(blur)
        clean_pf=pyramid(clean)
        before=model.neck(pf)
        variants=[before,model.neck(clean_pf)]
        for (d,r),delta in residual.items():
            modified=list(blur)
            modified[SLOTS[r]]=clean[SLOTS[r]] if d==r else blur[SLOTS[r]]+delta
            variants.append(model.neck(pyramid(modified)))
        lengths=torch.stack([residual[d,1].norm() for d in range(3)])
        common=lengths.min()
        for d in range(3):
            modified=list(blur)
            modified[2]=blur[2]+residual[d,1]*(common/lengths[d].clamp_min(1e-8))
            variants.append(model.neck(pyramid(modified)))
        shifted=list(blur)
        shifted[2]=blur[2]+native[1].reshape(40,40,-1).roll(6,dims=1).reshape(1600,-1)
        variants.append(model.neck(pyramid(shifted)))
        assert len(variants)==len(CONDITIONS)
        geoms=[]
        for k,feat in enumerate(variants):
            args=model.forward_transformer(feat,data)
            det=model.bbox_head.predict(**args,batch_data_samples=data)[0]
            boxes=box_convert(states['boxes'],'cxcywh','xyxy').clamp(0,1)*gt.new_tensor(shape*2)
            if k<2:
                ref=orig[i,2 if k==0 else 0]
                np.testing.assert_allclose(torch.cat((boxes,states['logits']),1).cpu(),ref,atol=.002,rtol=1e-5)
            ov=box_iou(gt,boxes)
            geoms.append(boxes[ov.argmax(1)].cpu().numpy())
            predictions[j,k]=torch.cat((det.bboxes,det.scores[:,None],det.labels[:,None]),1).cpu().numpy()
        all_geom.append(np.stack(geoms,1))
        if (j+1)%32==0: print(name,shard,j+1,len(idx),flush=True)
    save(f'{name}_{shard}',idx=idx,ids=np.asarray(indices),pred=predictions,boxes=np.concatenate(all_geom),
         probes=np.concatenate(probe_values),targets=np.concatenate(pts),alignment=np.asarray(alignment))


if __name__=='__main__':
    cv2.setNumThreads(1)
    name,task=sys.argv[1:]
    with torch.no_grad():
        model=load_model(name)
        if task=='fit':
            fit(model,name)
        else:
            evaluate(model,name,int(task))
