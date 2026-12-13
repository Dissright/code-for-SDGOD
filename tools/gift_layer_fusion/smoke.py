"""Check checkpoint compatibility, output identity and fusion-only gradients."""
import xml.etree.ElementTree as ET
from copy import deepcopy
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
import cv2
import torch
from mmengine.config import Config
from mmengine.registry import init_default_scope
from mmengine.structures import InstanceData

from mmdet.registry import MODELS
from mmdet.structures import DetDataSample


def batch(model, source, key, training):
    image = cv2.imread(str(source/'JPEGImages'/f'{key}.jpg'))
    height, width = image.shape[:2]
    scale = (640 / width, 640 / height)
    frame = torch.from_numpy(cv2.resize(image,(640,640))).permute(2,0,1).contiguous()
    sample = DetDataSample(metainfo=dict(img_shape=(640,640), ori_shape=(height,width), scale_factor=scale))
    if training:
        boxes, labels = [], []
        known = ('bus','bike','car','motor','person','rider','truck')
        for obj in ET.parse(source/'Annotations'/f'{key}.xml').getroot().findall('object'):
            label = obj.findtext('name')
            if label not in known or int(obj.findtext('difficult','0')):
                continue
            coords = [int(float(obj.findtext('bndbox/'+axis)))-1
                      for axis in ('xmin','ymin','xmax','ymax')]
            boxes.append(coords)
            labels.append(known.index(label))
        assert boxes
        gt = torch.tensor(boxes,dtype=torch.float32) * torch.tensor(scale).repeat(2)
        sample.gt_instances = InstanceData(bboxes=gt, labels=torch.tensor(labels))
    data = model.data_preprocessor(dict(inputs=[frame],data_samples=[sample]),training=training)
    return data['inputs'], data['data_samples']


def main():
    cv2.setNumThreads(1)
    init_default_scope('mmdet')
    cfg = Config.fromfile(str(ROOT/'configs/cauvis/gift_layer_fusion.py'))
    chk = torch.load(str(ROOT.parent/'GIFT/weights/gift_detr_dwd.pth'),map_location='cpu')['state_dict']
    source = ROOT/'data/daytime_sunny/VOC2007'
    keys = (ROOT/'data/mini_train4.txt').read_text().splitlines()
    # Get a stock GIFT prediction through the normal DINO entry point.
    original_cfg = deepcopy(cfg.model)
    original_cfg.type = 'DINO'
    original_cfg.backbone = dict(original_cfg.backbone)
    original_cfg.backbone.pop('fusion_mode')
    original_cfg.backbone.pop('fusion_rank')
    original_cfg.backbone['type'] = 'GIFTDINOv2'
    original = MODELS.build(original_cfg)
    original.load_state_dict(chk,strict=True)
    original.cuda().eval()
    with torch.no_grad():
        expected = original.predict(*batch(original,source,keys[0],False))[0].pred_instances
    del original

    for mode in ('self','add','gated'):
        torch.manual_seed(8)
        mode_cfg = deepcopy(cfg.model)
        mode_cfg.backbone.fusion_mode = mode
        model = MODELS.build(mode_cfg)
        missing, unexpected = model.load_state_dict(chk,strict=False)
        assert missing and all(k.startswith('backbone.fusion.') for k in missing) and not unexpected
        model.cuda().eval()
        with torch.no_grad():
            actual = model.predict(*batch(model,source,keys[0],False))[0].pred_instances
            for field in ('bboxes','scores','labels'):
                torch.testing.assert_close(actual[field], expected[field], rtol=0,atol=0)
        model.train()
        assert model.training and not model.backbone.training and model.backbone.fusion.training
        active = {name:p for name,p in model.named_parameters() if p.requires_grad}
        assert active and all(name.startswith('backbone.fusion.') for name in active)
        initial = {name:p.detach().clone() for name,p in active.items()}
        opt = torch.optim.AdamW(active.values(),lr=1e-4)
        scaler = torch.cuda.amp.GradScaler(init_scale=512)
        for key in keys[:2]:
            opt.zero_grad(set_to_none=True)
            with torch.cuda.amp.autocast():
                losses = model.loss(*batch(model,source,key,True))
                total = sum(v for k,v in losses.items() if 'loss' in k)
            assert torch.isfinite(total)
            scaler.scale(total).backward()
            scaler.unscale_(opt)
            assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in active.values())
            assert all(p.grad is None for p in model.parameters() if not p.requires_grad)
            scaler.step(opt)
            scaler.update()
        assert all(not torch.equal(p,initial[name]) for name,p in active.items())
        if mode == 'gated':
            assert model.backbone.fusion.gate.weight.abs().max()>0
        print(mode, sum(p.numel() for p in active.values()), 'exact input checkpoint replay, two finite AMP updates',float(total),flush=True)
        del model, opt, active, initial


if __name__=='__main__':
    main()
