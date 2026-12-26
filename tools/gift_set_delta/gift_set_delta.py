"""GIFT + SET-HBS + Delta, plus the plain-augmentation arm it must beat."""
import torch
from gift_delta import GIFTDeltaDINO, appearance
from gift_sethbs import GIFTWithSETHBS
from mmdet.models.detectors.dino import DINO
from mmdet.registry import MODELS


@MODELS.register_module()
class GIFTSetDeltaDINO(GIFTDeltaDINO, GIFTWithSETHBS):
    """L = L_det + L_det(HBS features) + delta_weight * L_delta.

    GIFTDeltaDINO.loss calls super().loss, which resolves to GIFTWithSETHBS
    here, so both auxiliary terms are added once. Inference is stock GIFT.
    """


@MODELS.register_module()
class GIFTAugDINO(DINO):
    """Stock GIFT, with Delta's perturbation used as ordinary augmentation."""

    def __init__(self, *args, aug_prob=0.5, **kwargs):
        super().__init__(*args, **kwargs)
        self.aug_prob = aug_prob

    def loss(self, batch_inputs, batch_data_samples):
        use = torch.rand(len(batch_inputs), 1, 1, 1, device=batch_inputs.device) < self.aug_prob
        return super().loss(torch.where(use, appearance(batch_inputs), batch_inputs),
                            batch_data_samples)
