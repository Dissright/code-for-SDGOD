# Copyright (c) OpenMMLab. All rights reserved.
"""SET Hierarchical Background Smoothing — port of official DNResBlock + HBS.

Source (verbatim logic):
  https://github.com/HuixinSun/SET
  file: mmdet/models/detectors/fcos_set.py
    - class DNResBlock
    - HBS application inside FCOS_set.forward_train (mask + denoisers)

Only the mmdet 2.x → 3.x wiring differs (registry, data_samples). The conv
block, residual form, kernel-from-stride formula, and mask/combine math are
kept identical to the official code. API is not included.
"""
import math
from typing import List, Sequence, Tuple

import torch
import torch.nn as nn
from torch import Tensor
from torch.nn.functional import interpolate

from mmdet.registry import MODELS
from mmdet.structures import SampleList


class DNResBlock(nn.Module):
    """HBS: scale-adaptive background smoothing block.

    Copied from HuixinSun/SET ``mmdet/models/detectors/fcos_set.py``.
    """

    def __init__(self, in_c=256, reduction=4, kernel_size=3):
        super().__init__()
        padding = (kernel_size - 1) // 2
        self.conv_block = nn.Sequential(
            nn.Conv2d(in_c, in_c // reduction, kernel_size, 1, padding,
                      bias=True),
            nn.ReLU(),
            nn.Conv2d(in_c // reduction, in_c, kernel_size, 1, padding,
                      bias=True))

    def forward(self, x):
        return x + self.conv_block(x)


def kernel_sizes_from_strides(strides: Sequence[int]) -> List[int]:
    """Official: ``[(int(math.log2(s)) // 2 * 2) + 1 for s in strides]``."""
    return [(int(math.log2(s)) // 2 * 2) + 1 for s in strides]


@MODELS.register_module()
class HierarchicalBackgroundSmoothing(nn.Module):
    """Official HBS applied to a list of multi-scale neck features.

    Builds a full-resolution GT binary mask, nearest-interpolates it to each
    level, then:
      dn_bg = DNResBlock(feat * (1 - mask))
      out   = dn_bg * (1 - mask) + feat * mask
    """

    def __init__(self,
                 in_channels: int = 256,
                 strides: Sequence[int] = (4, 8, 16, 32),
                 reduction: int = 4) -> None:
        super().__init__()
        self.strides = tuple(int(s) for s in strides)
        ks = kernel_sizes_from_strides(self.strides)
        self.denoisers = nn.ModuleList([
            DNResBlock(in_c=in_channels, reduction=reduction, kernel_size=k)
            for k in ks
        ])

    @staticmethod
    def build_binary_mask(batch_data_samples: SampleList, batch_inputs: Tensor
                          ) -> Tensor:
        """Match official mask construction (xyxy int slice on HxW image)."""
        b, _, h, w = batch_inputs.shape
        binary_mask = torch.zeros([b, 1, h, w], device=batch_inputs.device)
        for img_index, ds in enumerate(batch_data_samples):
            if (not hasattr(ds, 'gt_instances') or ds.gt_instances is None
                    or len(ds.gt_instances) == 0):
                continue
            boxes = ds.gt_instances.bboxes
            if boxes is None or boxes.numel() == 0:
                continue
            xyxy = boxes.tensor if hasattr(boxes, 'tensor') else boxes
            for bbox_index in range(xyxy.shape[0]):
                y1 = xyxy[bbox_index][1].int()
                y2 = xyxy[bbox_index][3].int()
                x1 = xyxy[bbox_index][0].int()
                x2 = xyxy[bbox_index][2].int()
                # clamp for safety (official assumes valid boxes)
                y1 = y1.clamp(0, h)
                y2 = y2.clamp(0, h)
                x1 = x1.clamp(0, w)
                x2 = x2.clamp(0, w)
                if y2 > y1 and x2 > x1:
                    binary_mask[img_index, 0, y1:y2, x1:x2] = 1
        return binary_mask

    def forward(self,
                feats: Tuple[Tensor, ...],
                binary_mask: Tensor) -> Tuple[Tensor, ...]:
        """Apply HBS given a full-res ``binary_mask`` [B,1,H,W]."""
        assert len(feats) == len(self.denoisers)
        x_set = []
        for i, feature in enumerate(feats):
            binary_mask_ = interpolate(
                binary_mask,
                size=(feature.shape[2], feature.shape[3]),
                mode='nearest')
            background_mask = 1 - binary_mask_
            # HBS: background smoothing (official lines)
            dn_feature_bg = self.denoisers[i](feature * background_mask)
            dn_feature = dn_feature_bg * background_mask + feature * binary_mask_
            x_set.append(dn_feature)
        return tuple(x_set)

    def forward_from_samples(self, feats: Tuple[Tensor, ...],
                             batch_data_samples: SampleList,
                             batch_inputs: Tensor) -> Tuple[Tensor, ...]:
        mask = self.build_binary_mask(batch_data_samples, batch_inputs)
        return self.forward(feats, mask)
