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
idx=np.sort(np.random.default_rng(20261129).choice(len(items),256,replace=False))
refs=[np.load(out.parent/f'scale_swap/gift_{n}_pred.npy',mmap_mode='r') for n in range(2)]
mode='A'
att={}
def patch(i,layer):
    forward=layer.forward
    def apply(x):
        y=forward(x)
        if mode in 'BCE':
            base=torch.nn.functional.linear(x,layer.weight,layer.bias)
            if mode=='B': y[...,:2048]=base[...,:2048]
            elif mode=='C': y[...,2048:]=base[...,2048:]
            else: y=base
        if i in (8,15,23):
            q,k,v=y.reshape(1,-1,3,16,64).permute(2,0,3,1,4)
            att[i]=((q[:,:,21::40]*0.125)@k.transpose(-1,-2)).softmax(-1)
        return y
    layer.forward=apply
for i in range(8,24):
    block=model.backbone.blocks[i].attn
    patch(i,block.qkv)
    p=block.proj
    p.forward=lambda x,p=p,f=p.forward:torch.nn.functional.linear(x,p.weight,p.bias) if mode=='D' else f(x)
start=time.time()
preds=np.empty((len(idx),5,2,300,6),np.float32)
tv=np.empty((len(idx),5,3))
for j,i in enumerate(idx):
    path=root/Path(items[i][0]); inputs=[]
    for view in ('clean','defocus'):
        im=cv2.imread(str(path.parents[3]/view/'VOC2007/JPEGImages'/path.name)); h,w=im.shape[:2]
        x=torch.from_numpy(cv2.resize(im,(640,640))).permute(2,0,1).contiguous()
        sample=DetDataSample(metainfo=dict(img_shape=(640,640),ori_shape=(h,w),scale_factor=(640/w,640/h)))
        inputs.append(model.data_preprocessor(dict(inputs=[x],data_samples=[sample]),training=False))
    for m,mode in enumerate('ABCDE'):
        for t,data in enumerate(inputs):
            feat=model.extract_feat(data['inputs'])
            dec=model.forward_transformer(feat,data['data_samples'])
            d=model.bbox_head.predict(**dec,batch_data_samples=data['data_samples'])[0]
            preds[j,m,t]=torch.cat((d.bboxes,d.scores[:,None],d.labels[:,None]),dim=-1).cpu().numpy()
            if not t: clean=att.copy()
            else: tv[j,m]=[.5*(att[k]-clean[k]).abs().sum(-1).mean().item() for k in sorted(att)]
    if j%16==0 or j==len(idx)-1:
        print(j+1,round(time.time()-start,1),np.max(abs(preds[j,0]-refs[i%2][i//2,[15,0]])),flush=True)
        np.savez(out/'probe.tmp.npz',idx=idx[:j+1],preds=preds[:j+1],tv=tv[:j+1])
        (out/'probe.tmp.npz').replace(out/'probe.npz')
