"""Short GIFT adapter gradient and equal-L2 intervention diagnostic."""
import os
import pickle
import sys
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import torch
from mmengine.config import Config
from mmengine.registry import init_default_scope
from mmengine.runner import load_checkpoint
from mmengine.structures import InstanceData
from torchvision.ops import box_convert, box_iou

from mmdet.registry import MODELS
from mmdet.structures import DetDataSample

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[1]
GROUPS = (range(8, 13), range(13, 18), range(18, 24))
RADIUS = (0.05, 0.20)
SPLITS = ('clean', 'defocus', 'daytime_foggy', 'dusk_rainy', 'night_rainy', 'Night-Sunny')
MODES = ['original', *[f'{k}_{r}' for r in RADIUS
                      for k in ('cls', 'box', 'balanced', 'projected')]]


def load_items():
    domains = defaultdict(list)
    for subset in ('clean', 'fdn', 'ns'):
        with (ROOT / f'work_dirs/size_gift/gift_{subset}.pkl').open('rb') as stream:
            d = pickle.load(stream)
        for path, (_, ann, _) in zip(d['paths'], d['results']):
            domains[Path(path).parents[2].name].append((ROOT / path, ann))
    rng = np.random.default_rng(8145)
    chosen = {}
    for domain, items in domains.items():
        count = 80 if domain == 'clean' else 56
        selection = sorted(rng.choice(len(items), count, replace=False))
        chosen[domain] = [items[i] for i in selection]
    chosen['defocus'] = [(p.parents[3] / 'defocus/VOC2007/JPEGImages' / p.name, ann)
                         for p, ann in chosen['clean']]
    return [(dom, path, ann) for dom in SPLITS for path, ann in chosen[dom]]


def load_train(shard, n=8):
    from mmdet.datasets.voc import SdgodDataset
    cfg = Config.fromfile(str(ROOT / 'configs/_base_/datasets/Sdgod_flat.py'))
    kwargs = dict(cfg.train_dataloader.dataset)
    kwargs.pop('type')
    kwargs['lazy_init'] = True
    kwargs['pipeline'] = []
    dataset = SdgodDataset(**kwargs)
    dataset.cat2label = {name: i for i, name in enumerate(dataset.metainfo["classes"])}
    path = ROOT / 'data/daytime_sunny/VOC2007/ImageSets/Main/train.txt'
    names = path.read_text().splitlines()
    sample_ids = np.random.default_rng(18201).permutation(len(names))
    # Disjoint candidate ranges for the four source gradient estimates.
    picked = []
    for i in sample_ids[64*shard:64*(shard+1)]:
        key = names[i].strip()
        info = dataset.parse_data_info(
            dict(img_id=key, file_name=f'JPEGImages/{key}.jpg',
                 xml_path=str(ROOT / 'data/daytime_sunny/VOC2007/Annotations' / f'{key}.xml')))
        valid = [x for x in info['instances'] if not x['ignore_flag']]
        if not valid:
            continue
        boxes = np.array([r['bbox'] for r in valid], dtype=np.float32)
        labels = np.array([r['bbox_label'] for r in valid], dtype=np.int64)
        picked.append((ROOT / info['img_path'], dict(bboxes=boxes, labels=labels)))
        if len(picked) == n:
            break
    assert len(picked) == n
    return picked


def batch(model, path, ann=None):
    image = cv2.imread(str(path))
    if image is None:
        raise FileNotFoundError(path)
    h, w = image.shape[:2]
    sf = (640/w, 640/h)
    x = torch.from_numpy(cv2.resize(image, (640, 640))).permute(2,0,1).contiguous()
    sample = DetDataSample(metainfo=dict(img_shape=(640,640), ori_shape=(h,w), scale_factor=sf))
    if ann is not None:
        boxes = torch.from_numpy(ann['bboxes'].copy()).float()
        boxes *= boxes.new_tensor(sf).repeat(2)
        sample.gt_instances = InstanceData(bboxes=boxes, labels=torch.from_numpy(ann['labels']))
    return model.data_preprocessor(dict(inputs=[x], data_samples=[sample]), training=ann is not None), (w,h)


def gradient(model, adapters, train):
    totals = torch.zeros((2, sum(p.numel() for _,p in adapters)), device='cuda')
    per_image = []
    torch.manual_seed(7831)
    # Keep dropout disabled. DINO still needs its training path for denoising and encoder losses.
    model.eval()
    model.training = True
    params = [p for _,p in adapters]
    for path, ann in train:
        d,_ = batch(model, path, ann)
        with torch.cuda.amp.autocast(enabled=True):
            l = model.loss(d['inputs'], d['data_samples'])
            cls = sum(v for k,v in l.items() if k.endswith('loss_cls'))
            box = sum(v for k,v in l.items() if k.endswith(('loss_bbox', 'loss_iou')))
        one = []
        for j, loss in enumerate((cls,box)):
            grad = torch.autograd.grad(loss*32., params, retain_graph=(j==0), allow_unused=True)
            flat = torch.cat([p.new_zeros(p.numel()) if g is None else g.detach().float().flatten()/32
                              for p,g in zip(params,grad)])
            assert torch.isfinite(flat).all() and flat.norm()>0, (path,j)
            totals[j] += flat / len(train)
            one.append(flat.cpu().numpy())
        per_image.append(np.stack(one))
        print('grad',path.name,len(ann['labels']),float(cls),float(box),flush=True)
    model.eval()
    return totals, np.stack(per_image)


def update_directions(grads, layer):
    cls,box = torch.nn.functional.normalize(grads,dim=1)
    mixed = cls + box
    projected = mixed.clone()
    for blocks in GROUPS:
        mask = (layer>=blocks.start)&(layer<blocks.stop)
        a,b=cls[mask],box[mask]
        dot = (a*b).sum().clamp(max=0)
        projected[mask] = a+b-dot*(a/a.square().sum().clamp_min(1e-20)+b/b.square().sum().clamp_min(1e-20))
    points = dict(cls=cls,box=box,balanced=mixed,projected=projected)
    return {key: value/value.norm() for key,value in points.items()}


@torch.no_grad()
def evaluate(model, items, capture):
    rows=[]
    entries=[]
    for dom,path,ann in items:
        d, (w,h) = batch(model,path)
        det=model.predict(d['inputs'], d['data_samples'])[0].pred_instances
        normalized = capture['boxes']
        scores = capture['logits'].sigmoid()
        boxes=box_convert(normalized,'cxcywh','xyxy').clamp(0,1)*normalized.new_tensor([w,h,w,h])
        gt=boxes.new_tensor(ann['bboxes'])
        ignore=boxes.new_tensor(ann['bboxes_ignore'])
        labels=torch.from_numpy(ann['labels']).cuda()
        iou=box_iou(gt,boxes)
        tops=iou.argmax(1)
        ix=torch.arange(len(gt),device='cuda')
        true=scores[:,labels].T
        candidates=iou>=.5
        scores_valid=true.masked_fill(~candidates,-1.)
        highest,selected=scores_valid.max(1)
        wrong=(scores[selected].scatter(1,labels[:,None],-1)).max(1).values
        bg=box_iou(torch.cat((gt,ignore)),boxes).amax(0) if len(gt)+len(ignore) else boxes.new_zeros(len(boxes))
        bg_scores=scores.masked_fill(bg[:,None]>=.1,-1.).max(0).values
        record=torch.stack((iou[ix,tops],true[ix,tops],highest,iou[ix,selected],
                            wrong,candidates.sum(1)),dim=1)
        rows.append(record.cpu().numpy())
        entries.append((bg_scores.cpu().numpy(),
                        torch.cat((det.bboxes,det.scores[:,None],det.labels[:,None]),1).cpu().numpy()))
    return np.concatenate(rows),np.stack([p[0] for p in entries]),np.stack([p[1] for p in entries])


@torch.no_grad()
def install(adapters, restore, step):
    at = 0
    for (_,p),original in zip(adapters,restore):
        end = at+p.numel()
        p.copy_(original if step is None else original-step[at:end].reshape_as(p))
        at = end


def main(shard):
    cv2.setNumThreads(1)
    init_default_scope('mmdet')
    gift = ROOT.parent / 'GIFT'
    config=Config.fromfile(str(gift/'configs/gift/gift_dinov2_dinohead_bs1x4_dwd.py'))
    model=MODELS.build(config.model)
    load_checkpoint(model,str(gift/'weights/gift_detr_dwd.pth'),map_location='cpu',strict=True)
    model.cuda()
    adapters=[]
    for name,p in model.named_parameters():
        select=name.startswith('backbone.blocks.') and p.requires_grad
        if select:
            adapters.append((name,p))
        p.requires_grad_(select)
    names=[n for n,_ in adapters]
    layer=torch.cat([torch.full((p.numel(),),int(n.split('.')[2]),device='cuda',dtype=torch.int16)
                     for n,p in adapters])
    assert len(adapters)==160
    backup=[p.detach().clone() for _,p in adapters]
    items=load_items()
    train=load_train(shard)
    (OUT/f'train_{shard}.txt').write_text('\n'.join(p.name for p,_ in train)+'\n')
    grads, by_image = gradient(model,adapters,train)
    steps=update_directions(grads,layer)
    capture={}
    def save(_,__,outputs):
        logits,boxes=outputs
        capture['logits']=logits[-1,0]
        capture['boxes']=boxes[-1,0]
    model.bbox_head.register_forward_hook(save)
    values=[]; backgrounds=[]; detections=[]
    for mode in MODES:
        if mode=='original':
            step=None
        else:
            k,r=mode.split('_')
            step=steps[k]*float(r)
        install(adapters,backup,step)
        val,bg,det=evaluate(model,items,capture)
        values.append(val);backgrounds.append(bg);detections.append(det)
        print('eval',mode,len(items),flush=True)
    install(adapters,backup,None)
    prefix=OUT/f'gift_{shard}'
    np.savez_compressed(prefix.with_suffix('.partial.npz'),modes=MODES,values=np.stack(values),backgrounds=np.stack(backgrounds),
                        detections=np.stack(detections),grads=grads.detach().cpu().numpy(),
                        grad_images=by_image,layer=layer.cpu().numpy(),names=names)
    os.replace(prefix.with_suffix('.partial.npz'),prefix.with_suffix('.npz'))


if __name__=='__main__':
    main(int(sys.argv[2]))
