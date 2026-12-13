# Copyright (c) OpenMMLab. All rights reserved.
"""Frozen DINO + SET HBS (no API).

Official SET ships only an FCOS wrapper
(``HuixinSun/SET:mmdet/models/detectors/fcos_set.py``). The paper Table 1
reports DINO-5scale gains, but that DINO wiring is **not open-sourced**.
This file ports the official HBS math (DNResBlock + mask combine) and
mirrors FCOS_set's training pattern: main loss on clean neck features, then
an auxiliary detection loss on HBS-enhanced features. Inference is identical
to FrozenDINO (HBS never runs).

Differences from official FCOS_set (documented for reviewers):
  - API (grad-based adversarial perturbation) omitted on purpose.
  - Aux head is the shared DINO transformer+bbox_head (no separate FCOS head).
  - Aux loss weight: each ``hbs_*`` term is ``loss * hbs_loss_weight``
    (default 1.0 = config ``scale``). We do **not** re-multiply the head's
    internal ``loss_weight`` a second time (official FCOS does that for
    cls/bbox/centerness; likely unintentional for DINO's many loss keys).
"""
from typing import Dict

from torch import Tensor

from mmdet.registry import MODELS
from mmdet.structures import SampleList
from mmdet.utils import OptConfigType
from .frozendino import FrozenDINO


@MODELS.register_module()
class FrozenDINOwithHBS(FrozenDINO):
    """FrozenDINO with training-only SET-HBS auxiliary detection loss."""

    def __init__(self,
                 *args,
                 hbs_cfg: OptConfigType = None,
                 hbs_loss_weight: float = 1.0,
                 **kwargs) -> None:
        super().__init__(*args, **kwargs)
        if hbs_cfg is None:
            hbs_cfg = dict(
                type='HierarchicalBackgroundSmoothing',
                in_channels=256,
                strides=(4, 8, 16, 32),
                reduction=4)
        self.hbs = MODELS.build(hbs_cfg)
        self.hbs_loss_weight = float(hbs_loss_weight)

    def loss(self, batch_inputs: Tensor,
             batch_data_samples: SampleList) -> Dict[str, Tensor]:
        # --- main path (identical to DetectionTransformer.loss) ---
        img_feats = self.extract_feat(batch_inputs)
        head_inputs = self.forward_transformer(img_feats, batch_data_samples)
        losses = self.bbox_head.loss(
            **head_inputs, batch_data_samples=batch_data_samples)

        # --- HBS aux path (official FCOS_set pattern, HBS only) ---
        hbs_feats = self.hbs.forward_from_samples(
            img_feats, batch_data_samples, batch_inputs)
        hbs_head_inputs = self.forward_transformer(hbs_feats,
                                                   batch_data_samples)
        hbs_losses = self.bbox_head.loss(
            **hbs_head_inputs, batch_data_samples=batch_data_samples)
        for k, v in hbs_losses.items():
            losses[f'hbs_{k}'] = v * self.hbs_loss_weight
        return losses
