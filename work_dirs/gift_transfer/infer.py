import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'size_gift/paired_probe'))
from idle_gpu import pick_idle_gpu
pick_idle_gpu()
import time, pickle, cv2, torch, numpy as np
from pathlib import Path
from mmengine.config import Config
from mmengine.registry import init_default_scope
from mmengine.runner import load_checkpoint
from mmdet.registry import MODELS
from mmdet.structures import DetDataSample
out=Path(__file__).resolve().parent
root=out.parents[1]
gift=root.parent/'GIFT'
cv2.setNumThreads(1)
init_default_scope('mmdet')
torch.set_grad_enabled(False)
model=MODELS.build(Config.fromfile(str(gift/'configs/gift/gift_dinov2_dinohead_bs1x4_dwd.py')).model)
load_checkpoint(model,str(gift/'weights/gift_detr_dwd.pth'),map_location='cpu',strict=True)
model.cuda().eval()
with (out.parent/'size_gift/gift_clean.pkl').open('rb') as f: dump=pickle.load(f)
items=sorted(zip(dump['paths'],dump['results']),key=lambda row:Path(row[0]).name)
assert len(items)==996 and list(model.backbone.out_indices)==[7,11,15,23]
ref=np.load(out.parent/'paired_ranking/gift.npy',mmap_mode='r')
assert ref.shape==(996,3,900,11)
first=np.sort(np.random.default_rng(20261129).choice(len(items),256,replace=False))
order=np.r_[first,np.setdiff1d(np.arange(len(items)),first)]
views=['clean','low_contrast','defocus']
# 0 frozen backbone, 1 gated Householder residual, 2 diagonal rescaling, 3 both.
mode=3
def install(layer):
    W=layer.weight
    R=W
    for u in torch.nn.functional.normalize(layer.hra_u,dim=1):
        v=u.unsqueeze(1)
        R=R-2*v@(v.T@R)
    H=W+layer.alpha*(layer.gate[:,None]*(R-W))
    D=layer.beta*(layer.diag_scale[:,None]*W)
    weights=[W,H,W+D,H+D]
    def project(x):return torch.nn.functional.linear(x,weights[mode],layer.bias)
    layer.forward=project
for i in range(8,24):
    for p in ('qkv','proj'):install(getattr(model.backbone.blocks[i].attn,p))
from torchvision.ops import box_convert
def capture(module,inputs,outputs):
    logits,boxes=outputs
    capture.s=logits[-1,0].sigmoid()
    capture.b=box_convert(boxes[-1,0],'cxcywh','xyxy').clamp(0,1)
model.bbox_head.register_forward_hook(capture)
start=time.time()
limit=int(sys.argv[1]) if len(sys.argv)>1 else 996
for offset in range(0,limit,16):
    file=out/f'part_{offset:04d}.npz'
    if file.exists():continue
    ids=order[offset:offset+16]
    raw=np.empty((len(ids),3,3,900,11),np.float32)
    errors=[]
    for j,i in enumerate(ids):
        path=root/Path(items[i][0])
        for t,view in enumerate(views):
            im=cv2.imread(str(path.parents[3]/view/'VOC2007/JPEGImages'/path.name)); h,w=im.shape[:2]
            x=torch.from_numpy(cv2.resize(im,(640,640))).permute(2,0,1).contiguous()
            scale=torch.tensor([w,h,w,h],device='cuda',dtype=torch.float32)
            for mode in range(4 if j==0 else 3):
                sample=DetDataSample(metainfo=dict(img_shape=(640,640),ori_shape=(h,w),scale_factor=(640/w,640/h)))
                model.test_step(dict(inputs=[x],data_samples=[sample]))
                arr=torch.cat([capture.b*scale,capture.s],dim=1).cpu().numpy()
                if mode==3:
                    err=np.max(np.abs(arr-ref[i,t]),axis=0);errors.append(err)
                    assert err[:4].max()<.002 and err[4:].max()<1e-5,err
                else:raw[j,mode,t]=arr
    assert np.isfinite(raw).all()
    np.savez(out/'partial.npz',idx=ids,raw=raw,errors=errors)
    (out/'partial.npz').replace(file)
    print(offset+len(ids),round(time.time()-start,1),np.max(errors),flush=True)
