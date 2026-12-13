"""Check the auxiliary gradient in isolation and run one full AMP update."""

import sys

import torch
from mmengine.config import Config
from mmengine.registry import init_default_scope
from mmengine.runner import Runner

from mmdet.registry import MODELS


def main(config, weights):
    torch.manual_seed(1201)
    init_default_scope('mmdet')
    cfg = Config.fromfile(config)
    cfg.model.type = 'GIFTWithSETHBS'
    cfg.train_dataloader.update(num_workers=0, persistent_workers=False)
    cfg.train_dataloader.dataset.ann_file = 'mini_train4.txt'
    batch = next(iter(Runner.build_dataloader(cfg.train_dataloader, seed=1201)))
    model = MODELS.build(cfg.model)
    state = torch.load(weights, map_location='cpu')['state_dict']
    missing, unexpected = model.load_state_dict(state, strict=False)
    assert set(missing) == {f'hbs.{key}' for key in model.hbs.state_dict()}
    assert not unexpected, unexpected
    del state
    model.cuda().train()

    adapter_parts = {'hra_u', 'alpha', 'gate', 'diag_scale', 'beta'}
    adapters = {}
    for name, param in model.backbone.named_parameters():
        is_adapter = name.rsplit('.', 1)[-1] in adapter_parts
        assert param.requires_grad == is_adapter, name
        if is_adapter:
            adapters[name] = param
    assert adapters and all(param.requires_grad for param in model.bbox_head.parameters())
    name = f'blocks.{len(model.backbone.blocks) - 1}.attn.proj.alpha'
    data = model.data_preprocessor(batch, training=True)
    with torch.cuda.amp.autocast():
        losses = model(**data, mode='loss')
        auxiliary = sum(value for key, value in losses.items() if key.startswith('hbs_'))
        total, _ = model.parse_losses(losses)
    assert torch.isfinite(auxiliary) and torch.isfinite(total)
    gradient, = torch.autograd.grad(auxiliary, adapters[name], retain_graph=True)
    assert torch.isfinite(gradient).all() and torch.count_nonzero(gradient)
    print(f'HBS-only loss {auxiliary.item():.6f}; {name} gradient {gradient.item():.6g}', flush=True)

    optimizer = torch.optim.AdamW([
        dict(params=[param for param in model.parameters() if param.requires_grad], lr=5e-5)
    ], weight_decay=1e-4)
    scaler = torch.cuda.amp.GradScaler(init_scale=512)
    scaler.scale(total).backward()
    scaler.unscale_(optimizer)
    assert all(param.grad is None for param in model.backbone.parameters()
               if not param.requires_grad)
    assert all(param.grad is not None for param in adapters.values())
    grad_norm = torch.nn.utils.clip_grad_norm_(
        [param for param in model.parameters() if param.requires_grad], 0.1,
        error_if_nonfinite=True)
    scaler.step(optimizer)
    scaler.update()
    print(f'Full AMP update passed; loss {total.item():.6f}; grad norm {grad_norm.item():.4f}; '
          f'peak reserved {torch.cuda.max_memory_reserved() / 2**30:.2f} GiB', flush=True)


if __name__ == '__main__':
    main(*sys.argv[1:])
