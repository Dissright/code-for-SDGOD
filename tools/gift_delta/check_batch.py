"""Check direct batch-2 AMP memory without starting training or updating weights."""
import sys
import time

import torch
from mmengine.config import Config
from mmengine.registry import init_default_scope
from mmengine.runner import Runner
from mmdet.registry import MODELS


def main(config, weights):
    torch.manual_seed(1201)
    init_default_scope('mmdet')
    cfg = Config.fromfile(config)
    cfg.train_dataloader.update(batch_size=2, num_workers=0, persistent_workers=False)
    cfg.train_dataloader.dataset.ann_file = 'mini_train4.txt'
    loader = Runner.build_dataloader(cfg.train_dataloader, seed=1201)
    model = MODELS.build(cfg.model)
    model.load_state_dict(torch.load(weights, map_location='cpu')['state_dict'], strict=True)
    model.cuda().train()
    # Keep space for both AdamW moment tensors, without applying an update.
    params = [p for p in model.parameters() if p.requires_grad]
    moments = [torch.zeros_like(p) for p in params for _ in range(2)]
    print('AdamW moments (MiB)', sum(t.numel()*t.element_size() for t in moments) / 2**20)
    for repeat in range(2):
        for batch in loader:
            model.zero_grad(set_to_none=True)
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            start = time.perf_counter()
            with torch.cuda.amp.autocast():
                data = model.data_preprocessor(batch, training=True)
                assert data['inputs'].shape == (2, 3, 640, 640)
                losses = model(**data, mode='loss')
                total, _ = model.parse_losses(losses)
            (total*512).backward()
            torch.cuda.synchronize()
            runtime = time.perf_counter()-start
            assert torch.isfinite(total) and all(torch.isfinite(p.grad).all() for p in params)
            print(f'batch=2 time={runtime:.3f}s loss={total.item():.4f} '
                  f'allocated={torch.cuda.max_memory_allocated()/2**30:.2f} GiB '
                  f'reserved={torch.cuda.max_memory_reserved()/2**30:.2f} GiB')
            del data, losses, total


if __name__ == '__main__':
    main(*sys.argv[1:])
