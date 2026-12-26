"""Two same-view paths. Only switch GIFT off in blocks 8 through 15."""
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
# Cache each effective GIFT weight once. The identity intervention uses its frozen weight.
remove=False
def install(layer,idx):
    W=layer.weight
    R=W
    for u in torch.nn.functional.normalize(layer.hra_u,dim=1):
        v=u.unsqueeze(1)
        R=R-2*v@(v.T@R)
    merged=W+layer.alpha*(layer.gate[:,None]*(R-W))
    merged=merged+layer.beta*(layer.diag_scale[:,None]*W)
    def project(x):
        return torch.nn.functional.linear(x,W if remove and idx<=15 else merged,layer.bias)
    layer.forward=project
for i in range(8,24):
    for p in ('qkv','proj'):install(getattr(model.backbone.blocks[i].attn,p),i)

def detect(feat,data):
    dec=model.forward_transformer(feat,data['data_samples'])
    d=model.bbox_head.predict(**dec,batch_data_samples=data['data_samples'])[0]
    return torch.cat([d.bboxes,d.scores[:,None],d.labels[:,None]],dim=1)
start=time.time()
for offset in range(0,len(order),16):
    file=out/f'part_{offset:04d}.npz'
    if file.exists():continue
    ids=order[offset:offset+16]
    preds=np.empty((len(ids),4,3,300,6),np.float32)
    errors=[]
    for j,i in enumerate(ids):
        path=root/Path(items[i][0])
        for t,view in enumerate(views):
            im=cv2.imread(str(path.parents[3]/view/'VOC2007/JPEGImages'/path.name)); h,w=im.shape[:2]
            x=torch.from_numpy(cv2.resize(im,(640,640))).permute(2,0,1).contiguous()
            sample=DetDataSample(metainfo=dict(img_shape=(640,640),ori_shape=(h,w),scale_factor=(640/w,640/h)))
            data=model.data_preprocessor(dict(inputs=[x],data_samples=[sample]),training=False)
            remove=False
            gift_feat=model.extract_feat(data['inputs'])
            remove=True
            alt=model.extract_feat(data['inputs'])
            remove=False
            if j==0:
                assert torch.equal(gift_feat[0],alt[0])
                assert all(not torch.equal(a,b) for a,b in zip(gift_feat[1:],alt[1:]))
            # A is replayed from pre-truncation boxes/scores. Verify by rerunning A on every 16th image.
            raw=torch.as_tensor(ref[i,t].copy(),device='cuda'); scores,k=raw[:,4:].flatten().topk(300)
            base=torch.cat([raw[k//7,:4],scores[:,None],(k%7)[:,None]],dim=1)
            if j==0:
                error=(detect(gift_feat,data)-base).abs().amax(0)
                errors.append(error.cpu().numpy())
                assert error[:4].max()<.002 and error[4]<1e-5 and error[5]==0,error
            cases=[base,detect((*gift_feat[:3],alt[3]),data),detect((*alt[:3],gift_feat[3]),data),detect(alt,data)]
            preds[j,:,t]=torch.stack(cases).cpu().numpy()
    assert np.isfinite(preds).all()
    np.savez(out/'partial.npz',idx=ids,preds=preds,errors=errors)
    (out/'partial.npz').replace(file)
    print(offset+len(ids),round(time.time()-start,1),np.max(errors),flush=True)
