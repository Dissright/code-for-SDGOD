"""Source-only checks: gradients, inference equivalence, speed and memory. No updates."""
import copy
import sys
import tempfile
import time

import torch
from mmengine.config import Config
from mmengine.registry import init_default_scope
from mmengine.runner import Runner
from mmdet.registry import MODELS

ARMS = ('DINO', 'GIFTAugDINO', 'GIFTWithSETHBS', 'GIFTDeltaDINO', 'GIFTSetDeltaDINO')
BATCHES = 12


def total(losses, keep):
    picked = {k: v for k, v in losses.items() if 'loss' in k and keep(k)}
    return sum(sum(v) if isinstance(v, (list, tuple)) else v for v in picked.values())


def flat_grad(loss, params, scale=512.):
    grads = torch.autograd.grad(loss * scale, params, retain_graph=True, allow_unused=True)
    return torch.cat([(torch.zeros_like(p) if g is None else g).float().flatten()
                      for g, p in zip(grads, params)]) / scale


def main(config, weights):
    init_default_scope('mmdet')
    cfg = Config.fromfile(config)
    src = cfg.data_root + cfg.train_dataloader.dataset.ann_file
    with tempfile.NamedTemporaryFile('w', suffix='.txt', delete=False) as f:
        f.writelines(open(src).readlines()[:2 * BATCHES])
    cfg.train_dataloader.update(num_workers=0, persistent_workers=False)
    cfg.train_dataloader.dataset.ann_file = f.name
    batches = list(Runner.build_dataloader(cfg.train_dataloader, seed=0))
    state = torch.load(weights, map_location='cpu')['state_dict']
    reference = None

    for arm in ARMS:
        torch.manual_seed(0)
        model = MODELS.build(dict(copy.deepcopy(cfg.model), type=arm))
        missing, unexpected = model.load_state_dict(state, strict=False)
        assert not unexpected and all(k.startswith('hbs.') for k in missing), (missing, unexpected)
        model.cuda().train()
        params = [p for p in model.backbone.parameters() if p.requires_grad]

        torch.cuda.reset_peak_memory_stats()
        times = []
        for batch in batches:
            data = model.data_preprocessor(batch, training=True)
            torch.cuda.synchronize()
            start = time.time()
            with torch.cuda.amp.autocast():
                loss, _ = model.parse_losses(model(**data, mode='loss'))
            assert torch.isfinite(loss), (arm, loss)
            (loss * 512).backward()
            torch.cuda.synchronize()
            times.append(time.time() - start)
            model.zero_grad(set_to_none=True)
        times = sorted(times[2:])
        print(f'{arm:18s} {times[len(times) // 2]:.3f} s/iter (forward+backward), '
              f'peak {torch.cuda.max_memory_reserved() / 2**30:.1f} GiB', flush=True)

        if arm == 'GIFTSetDeltaDINO':
            rows = []
            for batch in batches:
                data = model.data_preprocessor(batch, training=True)
                with torch.cuda.amp.autocast():
                    losses = model(**data, mode='loss')
                det = flat_grad(total(losses, lambda k: not k.startswith('hbs_') and k != 'loss_delta'), params)
                hbs = flat_grad(total(losses, lambda k: k.startswith('hbs_')), params)
                delta = flat_grad(losses['loss_delta'], params)
                cos = torch.nn.functional.cosine_similarity
                rows.append([det.norm(), hbs.norm(), delta.norm(),
                             cos(det, hbs, 0), cos(det, delta, 0)])
                del losses
            mid = torch.tensor(rows).median(0).values.tolist()
            print('Adapter gradient, median over batches: |det|=%.3g |hbs|=%.3g |delta|=%.3g '
                  'cos(det,hbs)=%.3f cos(det,delta)=%.3f' % tuple(mid))

        model.eval()
        with torch.no_grad():
            p = model.test_step(batches[0])[0].pred_instances
        out = (p.bboxes, p.scores, p.labels)
        if reference is None:
            reference = out
        for a, b in zip(reference, out):
            torch.testing.assert_close(a, b, rtol=0, atol=0)
        del model
        torch.cuda.empty_cache()
    print('PASS: all arms give identical predictions from the same GIFT weights.')


if __name__ == '__main__':
    main(*sys.argv[1:])
