"""Check both fixed branches at full scale on CPU, without training."""
from pathlib import Path
import torch
from mmengine.config import Config
from mmengine.registry import init_default_scope
from mmdet.registry import MODELS
from gift.inject_gift import ResidualGIFTInjectedLinear

init_default_scope('mmdet')
root = Path(__file__).resolve().parents[2]
configs = root/'configs/cauvis'
weights = [root.parent/'GIFT/weights/gift_detr_dwd.pth',
           root/'work_dirs/gift_delta/delta_1gpu_acc1_bs2_12ep/epoch_12.pth']


def build(file, kind, state):
    cfg = Config.fromfile(str(configs/file))
    cfg.model.type = kind
    model = MODELS.build(cfg.model)
    model.load_state_dict(state, strict=True)
    return model


@torch.no_grad()
def compare(kind, path):
    state = torch.load(path, map_location='cpu')['state_dict']
    old = build('gift_delta.py', kind, state)
    fixed = build('gift_delta_modes.py', kind, state)
    x = torch.randn(1, 3, 64, 64)
    old.eval()
    fixed.eval()
    for a, b in zip(old.backbone(x), fixed.backbone(x)):
        torch.testing.assert_close(a, b, atol=0, rtol=0)
    fixed.train()
    adapters = [m for m in fixed.backbone.modules() if isinstance(m, ResidualGIFTInjectedLinear)]
    assert len(adapters) == 32 and all(m.drop_path.training for m in adapters)
    assert all(p.requires_grad == (n.split('.')[-1] in {'alpha', 'beta', 'gate', 'diag_scale', 'hra_u'})
               for n, p in fixed.backbone.named_parameters())
    print(kind, 'strict load OK, identical eval feature maps on 64x64, all 32 DropPaths re-enabled')


torch.manual_seed(1201)
for kind, path in zip(('DINO', 'GIFTDeltaDINO'), weights):
    compare(kind, path)
