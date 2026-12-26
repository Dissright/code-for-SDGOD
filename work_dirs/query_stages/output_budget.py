"""Measure GIFT AP for multiple per-image output budgets from identical logits."""
import csv
import os
import pickle
import sys
from collections import defaultdict
from pathlib import Path

out=Path(__file__).resolve().parent
root=out.parents[1]
sys.path.insert(0,str(root/'work_dirs/size_gift/paired_probe'))
from idle_gpu import pick_idle_gpu
pick_idle_gpu()

import cv2
import numpy as np
import torch
from mmengine.config import Config
from mmengine.registry import init_default_scope
from mmengine.runner import load_checkpoint
from mmdet.registry import MODELS
from mmdet.structures import DetDataSample

from errors import ap, label_detections


def main():
    cv2.setNumThreads(1)
    init_default_scope('mmdet')
    folder=root.parent/'GIFT'
    config=Config.fromfile(str(folder/'configs/gift/gift_dinov2_dinohead_bs1x4_dwd.py'))
    model=MODELS.build(config.model)
    load_checkpoint(model,str(folder/'weights/gift_detr_dwd.pth'),map_location='cpu',strict=True)
    model.cuda().eval()
    model.bbox_head.test_cfg.max_per_img=6300
    budgets=(100,300,900,6300)
    rows=[]
    for split in ('clean','fdn','ns'):
        with (root/f'work_dirs/size_gift/gift_{split}.pkl').open('rb') as f:
            dump=pickle.load(f)
        by_domain=defaultdict(list)
        for orig in dump['paths']:
            path=Path(orig)
            by_domain[path.parents[2].name].append(path.name)
        selected=set()
        for dom,names in by_domain.items():
            names.sort()
            rng=np.random.default_rng(20261129)
            selected.update((dom,names[i]) for i in rng.choice(len(names),256 if dom=='clean' else 160,replace=False))
        stats=defaultdict(lambda:[[],[],[],0])
        for p,(_,ann,_) in zip(dump['paths'],dump['results']):
            path=root/Path(p)
            domain=path.parents[2].name
            if (domain,path.name) not in selected:
                continue
            for view in (('clean','defocus','low_contrast') if domain=='clean' else (domain,)):
                file=path if view==domain else path.parents[3]/view/'VOC2007/JPEGImages'/path.name
                im=cv2.imread(str(file))
                h,w=im.shape[:2]
                data=DetDataSample(metainfo=dict(img_shape=(640,640),ori_shape=(h,w),scale_factor=(640/w,640/h)))
                x=torch.from_numpy(cv2.resize(im,(640,640))).permute(2,0,1).contiguous()
                det=model.test_step(dict(inputs=[x],data_samples=[data]))[0].pred_instances.cpu().numpy()
                assert len(det.scores)==6300 and np.all(np.diff(det.scores)<=0)
                box=np.column_stack((det.bboxes,det.scores))
                chunks=[box[det.labels==c] for c in range(7)]
                for c,scores,types,n in label_detections(ann,chunks):
                    ranks=np.flatnonzero(det.labels==c)+1
                    item=stats[view,c]
                    item[0].append(scores.copy())
                    item[1].append(types)
                    item[2].append(ranks.astype('uint16'))
                    item[3]+=n
        for (view,c),(s,t,r,n) in stats.items():
            order=np.argsort(-np.concatenate(s),kind='stable')
            tt=np.concatenate(t)[order]
            rank=np.concatenate(r)[order]
            for k in budgets:
                tsub=tt[(tt!=6)&(rank<=k)]
                rows.append(dict(view=view,label=c,k=k,gt=n,ap=ap(tsub==0,n) if n else '',recall=(tsub==0).sum()/n if n else ''))
        print(split,'complete',flush=True)
    temp=out/'budget_ap.partial'
    with temp.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]); w.writeheader(); w.writerows(rows)
    os.replace(temp,out/'budget_ap.csv')


if __name__=='__main__':
    with torch.no_grad():
        main()
