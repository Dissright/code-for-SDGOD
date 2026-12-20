"""Source-only consistency of the GIFT residual on aligned patch tokens."""
from contextlib import contextmanager

import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
from gift.inject_gift import ResidualGIFTInjectedLinear
from mmdet.models.backbones.gift_backbone import GIFTDINOv2
from mmdet.models.detectors.dino import DINO
from mmdet.registry import MODELS


@MODELS.register_module()
class GIFTTrainableDINOv2(GIFTDINOv2):
    """Restore training flags recursively after validation, preserving GIFT freezing."""
    def train(self, mode=True):
        # Upstream train(True) only resets requires_grad. It leaves DropPath
        # in eval mode once the first validation loop has called eval().
        torch.nn.Module.train(self, mode)
        if mode:
            self._freeze_except_GIFT()
        return self


def appearance(x):
    # Photometry and low-pass filtering in normalized RGB, no spatial warp.
    b, c = x.shape[:2]
    gain = x.new_empty((b, 1, 1, 1)).uniform_(0.6, 1.4)
    bias = x.new_empty((b, c, 1, 1)).uniform_(-0.25, 0.25)
    mix = x.new_empty((b, 1, 1, 1)).uniform_(0., 1.)
    smooth = F.avg_pool2d(x, 5, stride=1, padding=2, count_include_pad=False)
    return torch.lerp(x, smooth, mix) * gain + bias


@contextmanager
def deterministic(block):
    # Also used during checkpoint replay. Restore even mixed train/eval flags.
    flags = [(m, m.training) for m in block.modules()]
    try:
        block.eval()
        yield
    finally:
        for m, training in flags:
            m.training = training


def adapted(block, x):
    with deterministic(block):
        return block(x)


@torch.no_grad()
def frozen(block, x):
    # Setting both residual coefficients to zero recovers the pretrained W.
    zeros = {name: torch.zeros_like(p) for name, p in block.named_parameters()
             if name.rsplit('.', 1)[-1] in ('alpha', 'diag_scale')}
    with deterministic(block):
        return torch.func.functional_call(block, zeros, x)


@MODELS.register_module()
class GIFTDeltaDINO(DINO):
    def __init__(self, *args, delta_weight=0.1, **kwargs):
        super().__init__(*args, **kwargs)
        self.delta_weight = delta_weight
        self.start = next(i for i, block in enumerate(self.backbone.blocks)
                          if isinstance(block.attn.qkv, ResidualGIFTInjectedLinear))
        self.levels = tuple(i for i in self.backbone.out_indices if i >= self.start)
        if not self.levels:
            raise ValueError('No adapted outputs in the backbone')

    def residuals(self, images):
        # The two paths share the entire frozen prefix. Omit CLS and compare
        # patches on their native grid, before the detector resizes each map.
        with torch.no_grad():
            base = self.backbone.prepare_tokens_with_masks(images)
            for i in range(self.start):
                base = adapted(self.backbone.blocks[i], base)
        tuned = base
        result = []
        for i in range(self.start, max(self.levels)+1):
            block = self.backbone.blocks[i]
            base = frozen(block, base)
            if torch.is_grad_enabled():
                tuned = checkpoint(adapted, block, tuned, use_reentrant=False)
            else:
                tuned = adapted(block, tuned)
            if i in self.levels:
                result.append((tuned[:, 1:].float() - base[:, 1:].float(),
                               base[:, 1:].float().square().mean((1, 2))))
        return result

    def consistency(self, clean, view):
        # Prevent AMP from reusing a detached cast of a trainable weight.
        with torch.cuda.amp.autocast(enabled=torch.is_autocast_enabled(), cache_enabled=False):
            with torch.no_grad():
                teacher = self.residuals(clean)
            student = self.residuals(view)
        terms = []
        for (target, energy), (pred, _) in zip(teacher, student):
            # A 1% RMS floor bounds the normalization near identity at init.
            scale = target.square().mean((1, 2)) + 1e-4 * energy
            terms.append((pred-target).square().mean((1, 2)) / scale.clamp_min(1e-8))
        return torch.stack(terms).mean()

    def loss(self, batch_inputs, batch_data_samples):
        losses = super().loss(batch_inputs, batch_data_samples)
        losses['loss_delta'] = self.delta_weight * self.consistency(
            batch_inputs, appearance(batch_inputs))
        return losses
