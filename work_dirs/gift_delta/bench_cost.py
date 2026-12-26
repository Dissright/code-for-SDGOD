import torch, time, statistics
from mmengine.registry import init_default_scope
from mmengine.runner import Runner
from mmengine.config import Config
from mmdet.registry import MODELS
from mmdet.models.detectors.dino import DINO
import gift_delta
init_default_scope('mmdet')
torch.manual_seed(1201)
cfg=Config.fromfile('configs/cauvis/gift_delta.py')
cfg.train_dataloader.update(num_workers=0, persistent_workers=False)
cfg.train_dataloader.dataset.ann_file='mini_train4.txt'
loader=Runner.build_dataloader(cfg.train_dataloader, seed=1201)
m=MODELS.build(cfg.model)
m.load_state_dict(torch.load('../GIFT/weights/gift_detr_dwd.pth',map_location='cpu')['state_dict'],strict=True)
m.cuda().train()
batches=[m.data_preprocessor(b, training=True) for b in loader]
ck=gift_delta.checkpoint
for mode in ('gift','delta','no_recompute','gift','delta'):
    gift_delta.checkpoint=(lambda fn,*args,**kw:fn(*args)) if mode=='no_recompute' else ck
    times=[]
    torch.cuda.reset_peak_memory_stats()
    for i in range(10):
        d=batches[i%4];m.zero_grad(set_to_none=True)
        torch.manual_seed(1201+i)
        torch.cuda.synchronize();t=time.perf_counter()
        with torch.cuda.amp.autocast():
            losses=(DINO.loss if mode=='gift' else type(m).loss)(m,d['inputs'],d['data_samples'])
            loss,_=m.parse_losses(losses)
        (loss*256).backward()
        torch.cuda.synchronize();times.append(time.perf_counter()-t)
        assert torch.isfinite(loss)
        del loss, losses
    print(mode,round(statistics.mean(times[2:]),4),round(torch.cuda.max_memory_allocated()/2**30,2),flush=True)
