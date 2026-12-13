"""Aligned residual fusion before GIFT's existing detection pyramid."""
import torch
from torch import nn
from torch.nn import functional as F

from mmdet.models.backbones.gift_backbone import GIFTDINOv2
from mmdet.models.detectors.dino import DINO
from mmdet.registry import MODELS


class AlignedResidual(nn.Module):
    """Use a low-rank residual at each corresponding ViT token."""

    def __init__(self, channels, rank, mode):
        super().__init__()
        if mode not in ('self', 'add', 'gated'):
            raise ValueError(f'Unsupported fusion mode: {mode}')
        self.mode = mode
        self.reduce = nn.Linear(channels, rank, bias=False)
        self.expand = nn.Linear(rank, channels, bias=False)
        nn.init.zeros_(self.expand.weight)
        if mode == 'gated':
            self.gate = nn.Linear(2 * rank, 1)
            nn.init.zeros_(self.gate.weight)
            nn.init.zeros_(self.gate.bias)

    def embedding(self, feature):
        x = feature.permute(0, 2, 3, 1)
        return self.reduce(F.layer_norm(x, (x.shape[-1],)))

    def forward(self, middle, deep):
        donor = middle if self.mode == 'self' else deep
        hidden = self.embedding(donor)
        residual = self.expand(F.gelu(hidden))
        if self.mode == 'gated':
            condition = torch.cat((self.embedding(middle), hidden), dim=-1)
            residual = 2 * self.gate(condition).sigmoid() * residual
        return middle + residual.permute(0, 3, 1, 2)


@MODELS.register_module()
class AlignedGIFTBackbone(GIFTDINOv2):
    def __init__(self, *, fusion_mode='gated', fusion_rank=32, **kwargs):
        super().__init__(**kwargs)
        if tuple(self.out_indices) != (7, 11, 15, 23):
            raise ValueError('Fusion expects the four native GIFT output blocks.')
        self.requires_grad_(False)
        self.fusion = AlignedResidual(self.embed_dim, fusion_rank, fusion_mode)

    def train(self, mode=True):
        # Keep pre-existing GIFT adapters deterministic during the comparison.
        nn.Module.train(self, False)
        self.fusion.train(mode)
        return self

    def forward_features(self, x, masks=None):
        features = super().forward_features(x, masks)
        features[2] = self.fusion(features[2], features[3])
        return features


@MODELS.register_module()
class AlignedGIFTDINO(DINO):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.requires_grad_(False)
        self.backbone.fusion.requires_grad_(True)
