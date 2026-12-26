"""Log all-patch mean rotation responses with no boxes or class labels as inputs."""
import pickle
import time

import cv2
import numpy as np
import torch
from mmengine.config import Config
from mmengine.registry import init_default_scope
from mmdet.registry import MODELS

from axes import ORDER, OUT, WORK, ROOT
from probe import GIFT, VIEWS, instrument


@torch.inference_mode()
def main():
    dest = OUT/'controls'/'patches'
    dest.mkdir(exist_ok=True)
    cv2.setNumThreads(1)
    init_default_scope('mmdet')
    cfg = Config.fromfile(str(GIFT/'configs/gift/gift_dinov2_dinohead_bs1x4_dwd.py'))
    model = MODELS.build(cfg.model)
    model.load_state_dict(torch.load(GIFT/'weights/gift_detr_dwd.pth', map_location='cpu')['state_dict'], strict=True)
    model.eval().cuda()
    with (WORK/'size_gift/gift_clean.pkl').open('rb') as f:
        paths = sorted(pickle.load(f)['paths'], key=lambda p:p.split('/')[-1])
    assert len(paths) == len(ORDER)
    # Uniform average over all 40 x 40 patch tokens, excluding CLS.
    buf={'mask': torch.full((1,1600), 1./1600, device='cuda')}
    gen=torch.Generator().manual_seed(723)
    errors=[instrument(getattr(b.attn,p),buf,gen) for b in model.backbone.blocks[8:] for p in ('qkv','proj')]
    print('reconstruction',max(errors),flush=True)
    start=time.monotonic()
    for j in range(0,len(ORDER),16):
        file=dest/f'mean_{j:04d}.npz'
        if file.exists():
            continue
        ids=ORDER[j:j+16]
        means=[]
        for i in ids:
            path=ROOT/paths[i]
            assert path.parents[2].name=='clean'
            for view in VIEWS:
                im=cv2.imread(str(path.parents[3]/view/'VOC2007/JPEGImages'/path.name))
                image=torch.from_numpy(cv2.resize(im,(640,640))).permute(2,0,1).contiguous()
                inp=model.data_preprocessor(dict(inputs=[image]),False)['inputs']
                buf.update({key:[] for key in ('rot','base','diag','random')})
                model.backbone.forward_features(inp)
                means.append(torch.cat(buf['rot']))
        data=torch.stack(means).reshape(len(ids),4,32,6).cpu().numpy()
        assert np.isfinite(data).all()
        tmp=file.with_suffix('.tmp.npz')
        np.savez(tmp,idx=ids,means=data,views=VIEWS)
        tmp.replace(file)
        print(j+len(ids),round(time.monotonic()-start,1),flush=True)


if __name__=='__main__':
    main()
