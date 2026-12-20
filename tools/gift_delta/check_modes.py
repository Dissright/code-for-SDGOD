"""Exercise the real train → validate → train transitions without taking an optimizer step."""
from pathlib import Path
import torch
from mmengine.config import Config
from mmengine.registry import init_default_scope
from mmdet.registry import MODELS
from gift.inject_gift import ResidualGIFTInjectedLinear

init_default_scope('mmdet')
root = Path(__file__).resolve().parents[2]
torch.manual_seed(1201)


def check(kind):
    cfg = Config.fromfile(str(root/'configs/cauvis/gift_delta.py'))
    cfg.model.backbone.type = kind
    cfg.model.backbone.update(img_size=64, embed_dim=64, num_heads=4, init_cfg=None)
    model = MODELS.build(cfg.model)
    layers = [m for m in model.backbone.modules() if isinstance(m, ResidualGIFTInjectedLinear)]
    assert len(layers) == 32
    flags = [p.requires_grad for p in model.backbone.parameters()]
    x = torch.randn(1, 3, 64, 64)
    for training in (True, False, True):
        model.train(training)
        active = sum(layer.drop_path.training for layer in layers)
        with torch.no_grad():
            masks = [int(layer.drop_path(torch.ones(1)).item() == 0) for _ in range(20) for layer in layers]
        print(kind, 'train' if training else 'eval', active, 'active;', sum(masks), 'zero masks of', len(masks))
        if kind != 'GIFTDINOv2':
            assert active == len(layers)*training and bool(sum(masks)) == training
            assert flags == [p.requires_grad for p in model.backbone.parameters()]
            if training:
                before = [m.training for m in model.modules()]
                loss = model.consistency(x, x)
                loss.backward()
                assert loss == 0 and before == [m.training for m in model.modules()]
                assert all(p.grad is None for p in model.backbone.parameters() if not p.requires_grad)
    return set(model.state_dict())


if __name__ == '__main__':
    original = check('GIFTDINOv2')
    assert original == check('GIFTTrainableDINOv2')
