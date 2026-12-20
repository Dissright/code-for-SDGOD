"""Source-only forward/backward checks. No optimizer or parameter updates."""
import sys

import torch
from mmengine.config import Config
from mmengine.registry import init_default_scope
from mmengine.runner import Runner
from mmdet.registry import MODELS


def prediction(model, batch):
    model.eval()
    with torch.no_grad():
        p = model.test_step(batch)[0].pred_instances
        return [a.clone() for a in (p.bboxes, p.scores, p.labels)]


def check_grads(model, batch, identity):
    model.train()
    data = model.data_preprocessor(batch, training=True)
    x = data['inputs']
    keys = {'alpha', 'beta', 'gate', 'diag_scale', 'hra_u'}
    params = []
    for name, p in model.backbone.named_parameters():
        assert p.requires_grad == (name.split('.')[-1] in keys), name
        if p.requires_grad:
            params.append(p)
    assert params
    flags = [m.training for m in model.backbone.modules()]
    with torch.cuda.amp.autocast():
        with torch.no_grad():
            same = model.consistency(x, x)
            assert same < 1e-7, same
        losses = model(**data, mode='loss')
        total, _ = model.parse_losses(losses)
        aux = losses['loss_delta']
    assert torch.isfinite(total) and torch.isfinite(aux), (total, aux)
    assert (aux.item() == 0) == identity, aux
    print(f'identity={identity}, same={same.item():.4g}, aux={aux.item():.6g}, total={total.item():.6g}')
    # Scale like the configured AMP loss, then inspect without updating.
    scale = 512.
    isolated = torch.autograd.grad(aux*scale, params, retain_graph=True)
    vec = torch.cat([g.float().flatten() for g in isolated])/scale
    assert torch.isfinite(vec).all() and (vec.norm().item() == 0) == identity
    (total*scale).backward()
    assert [m.training for m in model.backbone.modules()] == flags
    assert all(p.grad is None for p in model.backbone.parameters() if not p.requires_grad)
    assert all(p.grad is not None for p in params)
    assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
    full = torch.cat([p.grad.float().flatten() for p in params])/scale
    print(f'PEFT gradient norms, aux={vec.norm().item():.6g}, joint={full.norm().item():.6g}, '
          f'peak allocated={torch.cuda.max_memory_allocated()/2**30:.2f} GiB, '
          f'peak reserved={torch.cuda.max_memory_reserved()/2**30:.2f} GiB')
    assert full.norm() > 0
    model.zero_grad(set_to_none=True)


def main(config, weights):
    torch.manual_seed(1201)
    init_default_scope('mmdet')
    cfg = Config.fromfile(config)
    cfg.train_dataloader.update(num_workers=0, persistent_workers=False)
    cfg.train_dataloader.dataset.ann_file = 'mini_train4.txt'
    batch = next(iter(Runner.build_dataloader(cfg.train_dataloader, seed=1201)))
    model = MODELS.build(cfg.model)
    model.init_weights()
    model.cuda()
    check_grads(model, batch, identity=True)
    state = torch.load(weights, map_location='cpu')['state_dict']
    model.load_state_dict(state, strict=True)
    check_grads(model, batch, identity=False)
    pred = prediction(model, batch)
    del model
    control = MODELS.build(dict(Config.fromfile(config).model, type='DINO'))
    control.load_state_dict(state, strict=True)
    for a, b in zip(pred, prediction(control.cuda(), batch)):
        torch.testing.assert_close(a, b, rtol=0, atol=0)
    print('PASS: stock GIFT boxes, scores and labels identical. No optimizer used.')


if __name__ == '__main__':
    main(*sys.argv[1:])
