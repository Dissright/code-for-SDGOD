"""DINOv2-L with generic per-block bottleneck adapters.

The ViT itself stays frozen; a small independent adapter is inserted after each
transformer block so that the feature extractor can adapt to the detection
task. This is the standard parameter-efficient tuning recipe and is meant as a
neutral control: it measures how much backbone adaptability alone is worth,
independently of any robustness objective placed on top of it.
"""

from typing import List, Optional, Sequence

import torch
from torch import Tensor, nn
from torch.utils.checkpoint import checkpoint

from mmdet.registry import MODELS

from .dino_v2 import DinoVisionTransformer
from .reins_utils import set_requires_grad, set_train


class BottleneckAdapter(nn.Module):
    """Residual down-project / activate / up-project adapter.

    The up-projection starts at zero so the wrapped backbone initially
    reproduces the frozen model exactly, while the down-projection still
    receives gradient from the first step.
    """

    def __init__(self, embed_dims: int, bottleneck: int) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(embed_dims)
        self.down = nn.Linear(embed_dims, bottleneck)
        self.act = nn.GELU()
        self.up = nn.Linear(bottleneck, embed_dims)
        self.gate = nn.Parameter(torch.ones(1))
        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.trunc_normal_(self.down.weight, std=0.02)
        nn.init.zeros_(self.down.bias)
        nn.init.zeros_(self.up.weight)
        nn.init.zeros_(self.up.bias)
        nn.init.ones_(self.gate)

    def forward(self, x: Tensor) -> Tensor:
        return x + self.gate * self.up(self.act(self.down(self.norm(x))))


@MODELS.register_module()
class AdapterDINOv2(DinoVisionTransformer):
    """Frozen DINOv2 whose patch tokens are refined by per-block adapters.

    Args:
        bottleneck (int): Adapter hidden width. 96 gives ~4.8M trainable
            parameters over 24 blocks, i.e. about 1.6% of the backbone.
        adapt_layers (Sequence[int], optional): Blocks to adapt. Defaults to
            every block.
        with_cp (bool): Recompute each block during backward instead of
            keeping its activations. Needed on a single 24GB card when
            xFormers is unavailable, since the fallback attention keeps the
            full attention matrix of every block.
    """

    def __init__(self,
                 bottleneck: int = 96,
                 adapt_layers: Optional[Sequence[int]] = None,
                 with_cp: bool = False,
                 **kwargs) -> None:
        super().__init__(**kwargs)
        self.with_cp = with_cp
        if self.chunked_blocks:
            raise ValueError(
                'AdapterDINOv2 expects block_chunks=0 so that the blocks are '
                'a flat ModuleList.')
        layers = range(len(self.blocks)) if adapt_layers is None else adapt_layers
        self.adapt_layers = sorted(int(i) for i in layers)
        self.adapter = nn.ModuleDict({
            str(index): BottleneckAdapter(self.embed_dim, bottleneck)
            for index in self.adapt_layers
        })

    def init_weights(self) -> None:
        # The pretrained checkpoint carries no adapter weights, so restore the
        # zero-initialised state after it is loaded.
        super().init_weights()
        for adapter in self.adapter.values():
            adapter.reset_parameters()

    def forward_features(self, x: Tensor, masks=None) -> List[Tensor]:
        if isinstance(x, list):
            return self.forward_features_list(x, masks)

        batch_size, _, height, width = x.shape
        feat_h, feat_w = height // self.patch_size, width // self.patch_size
        x = self.prepare_tokens_with_masks(x, masks)

        outs = []
        for index, block in enumerate(self.blocks):
            # `self.training` is False even while the detector trains, because
            # set_train() puts every non-adapter submodule in eval mode, so key
            # off grad mode instead.
            if self.with_cp and torch.is_grad_enabled():
                # use_reentrant=False is required: the input to block 0 comes
                # from the frozen patch embedding and does not require grad.
                x = checkpoint(block, x, use_reentrant=False)
            else:
                x = block(x)
            if str(index) in self.adapter:
                cls_token, patch_tokens = torch.tensor_split(x, [1], dim=1)
                patch_tokens = self.adapter[str(index)](patch_tokens)
                x = torch.cat([cls_token, patch_tokens], dim=1)
            if index in self.out_indices:
                outs.append(x[:, 1:, :].permute(0, 2, 1).reshape(
                    batch_size, -1, feat_h, feat_w).contiguous())
        return outs

    def train(self, mode: bool = True) -> 'AdapterDINOv2':
        if not mode:
            super().train(mode)
            return self
        set_requires_grad(self, ['adapter'])
        set_train(self, ['adapter'])
        return self
