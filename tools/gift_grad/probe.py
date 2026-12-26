"""No optimizer, no weight mutation. Source-only per-image PEFT gradients."""
from pathlib import Path
import time
import numpy as np
import cv2
import torch
from mmengine.config import Config
from mmengine.registry import init_default_scope
from mmengine.structures import InstanceData
from mmdet.registry import MODELS
from mmdet.structures import DetDataSample
from mmdet.datasets.voc import SdgodDataset

ROOT = Path(__file__).resolve().parents[2]
GIFT = ROOT.parent/'GIFT'
OUT = ROOT/'work_dirs/gift_grad'
CACHE = Path('/dev/shm/gift_grad_yanjianhang_v1')
VIEWS = ['clean','contrast','blur','jpeg','repeat']
TYPES = ['hra_u','alpha','gate','diag_scale','beta']


def samples(exclude=()):
    cfg = Config.fromfile(str(ROOT/'configs/_base_/datasets/Sdgod_flat.py'))
    args = dict(cfg.train_dataloader.dataset)
    args.pop('type')
    dataset = SdgodDataset(**dict(args, lazy_init=True, pipeline=[]))
    dataset.cat2label = {c:i for i,c in enumerate(dataset.metainfo['classes'])}
    base = ROOT/'data/daytime_sunny/VOC2007'
    used = set(exclude)
    for split,seed in [('train',12341),('test',12342)]:
        names = (base/f'ImageSets/Main/{split}.txt').read_text().splitlines()
        count = 0
        for name in np.random.default_rng(seed).permutation(names):
            key = name.strip()
            info = dataset.parse_data_info(dict(img_id=key, file_name=f'JPEGImages/{key}.jpg',
                        xml_path=str(base/f'Annotations/{key}.xml')))
            keep = [x for x in info['instances'] if not x['ignore_flag']]
            if not keep or key in used:
                continue
            used.add(key)
            yield key, base/f'JPEGImages/{key}.jpg', np.array([x['bbox'] for x in keep],np.float32), np.array([x['bbox_label'] for x in keep],np.int64)
            count += 1
            if count == 64:
                break
        assert count==64


def views(image):
    yield image
    yield np.rint(image*.4).astype(np.uint8)
    y,x = np.mgrid[-6:7,-6:7]
    k = (x*x+y*y<=36).astype('float32')
    yield cv2.filter2D(image,-1,k/k.sum())
    ok,jpeg = cv2.imencode('.jpg',image,[cv2.IMWRITE_JPEG_QUALITY,10])
    assert ok
    yield cv2.imdecode(jpeg,cv2.IMREAD_COLOR)
    yield image


def get_grad(model,params,im,boxes,labels,seed):
    h,w = im.shape[:2]
    size = (640/w,640/h)
    sample = DetDataSample(metainfo=dict(img_shape=(640,640),ori_shape=(h,w),scale_factor=size))
    sample.gt_instances = InstanceData(bboxes=torch.from_numpy(boxes)*torch.tensor(size*2),labels=torch.from_numpy(labels))
    img = torch.from_numpy(cv2.resize(im,(640,640))).permute(2,0,1).contiguous()
    batch = model.data_preprocessor(dict(inputs=[img],data_samples=[sample]),training=True)
    torch.manual_seed(seed)
    losses = model.loss(batch['inputs'],batch['data_samples'])
    loss = sum(x for k,x in losses.items() if 'loss' in k)
    grad = torch.autograd.grad(loss,params)
    vector = torch.cat([g.detach().flatten() for g in grad])
    assert torch.isfinite(vector).all() and vector.norm()>0
    return vector.cpu().numpy(),loss.item()


def setup():
    cv2.setNumThreads(1)
    init_default_scope('mmdet')
    torch.manual_seed(1701)
    model = MODELS.build(Config.fromfile(str(GIFT/'configs/gift/gift_dinov2_dinohead_bs1x4_dwd.py')).model)
    model.load_state_dict(torch.load(GIFT/'weights/gift_detr_dwd.pth',map_location='cpu')['state_dict'],strict=True)
    model.cuda().eval()
    model.training = True  # DINO training losses only. All stochastic modules stay in eval.
    params,kind = [],[]
    for name,p in model.named_parameters():
        chosen = name.startswith('backbone.blocks.') and p.requires_grad
        p.requires_grad_(chosen)
        if chosen:
            params.append(p)
            kind.extend([TYPES.index(name.split('.')[-1])]*p.numel())
    assert len(params)==160 and not any(m.training for m in list(model.modules())[1:])
    backup = [p.detach().clone() for p in params]
    kind = np.array(kind,dtype=np.int8)
    return model,params,kind,backup


def main():
    model,params,kind,backup = setup()
    examples = list(samples())
    assert len(examples)==128
    print('PEFT tensors, parameters, samples',len(params),len(kind),len(examples))
    start = time.monotonic()
    all_grad,losses = [],[]
    for i,(name,path,boxes,labels) in enumerate(examples):
        dest = CACHE/f'g{i:03d}.npz'
        if not dest.exists():
            image = cv2.imread(str(path))
            assert image is not None, path
            grad,loss = zip(*(get_grad(model,params,im,boxes,labels,29000+i+1000*(t==4))
                              for t,im in enumerate(views(image))))
            if i==0:
                again,_ = get_grad(model,params,image,boxes,labels,29000)
                cos = np.dot(grad[0],again)/(np.linalg.norm(grad[0])*np.linalg.norm(again))
                print('same seed clean cosine',cos)
                assert cos>.999
            tmp = dest.with_suffix('.tmp.npz')
            np.savez(tmp,grad=grad,loss=loss,name=name)
            tmp.replace(dest)
        with np.load(dest) as f:
            assert f['name']==name and f['grad'].shape==(5,len(kind))
            all_grad.append(f['grad'])
            losses.append(f['loss'])
        if i%8==7 or i==0:
            print('images',i+1,'seconds',round(time.monotonic()-start,1),'peak MiB',torch.cuda.max_memory_allocated()//2**20)
    assert all(torch.equal(p,b) and p.grad is None for p,b in zip(params,backup))
    print('PEFT unchanged, no optimizer')
    g = np.vstack(all_grad)
    grams = {}
    for k,name in enumerate(TYPES):
        a = np.ascontiguousarray(g[:,kind==k],dtype=np.float64)
        grams[name] = a@a.T
    tmp = OUT/'gram.tmp.npz'
    np.savez(tmp,**grams,loss=losses,names=[x[0] for x in examples],views=VIEWS,
             labels=[np.bincount(x[3],minlength=7) for x in examples])
    tmp.replace(OUT/'gram.npz')
    print('complete')


if __name__=='__main__':
    main()
