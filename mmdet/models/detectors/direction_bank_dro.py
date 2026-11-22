"""Worst-case training over a measured bank of domain-shift directions.

Earlier attempts perturbed features inside an isotropic ball whose radius was a
tuned hyper-parameter. Measurement showed why that failed: the worst case found
inside such a ball moved the risk by about half a percent, because almost no
direction in a 8192-dimensional ball resembles a domain shift.

This module replaces the ball with a low-dimensional subspace spanned by
directions that were measured, offline and without any target image, from two
complementary sources. Photometric augmentation of source images supplies the
low-level weather axes; a fixed generic vocabulary carried through a
source-fit CLIP-to-backbone map supplies the semantic ones. Against the real
source-to-target shifts the bank spans 0.66 to 0.97, versus 0.03 to 0.05 for a
random subspace of equal size.

The inner maximisation is one normalised ascent step on the subspace
coefficients, so the cost is one extra forward and one extra backward and does
not grow with the size of the bank. The perturbation budget is set from the
measured shift norms rather than tuned: the real shifts have norm 101 to 201 in
standardised style units, against a source per-image spread of 90.
"""

from typing import Dict, List, Sequence

import numpy as np
import torch
from torch import Tensor

from mmdet.registry import MODELS

from .context_dro_dino import context_masks
from .frozendino import FrozenDINO, detach_everything


@MODELS.register_module()
class DirectionBankDRODINO(FrozenDINO):
    """FrozenDINO trained against the worst shift inside a measured subspace.

    Args:
        bank_path: npz written by ``tools/pseudo_domain/bank_span.py``. It holds
            the directions, the greedy ordering, and the source style
            statistics the directions were standardised by.
        num_directions: how many directions to keep, in greedy order. Eight
            reach 95% of the span of all twenty-two.
        shift_norm: perturbation budget in standardised style units. The
            measured source-to-target shifts range from 101 to 201.
        loss_weight: weight on the worst-case risk.
        warmup_iters: clean-only iterations before the adversary switches on.
        context_only: restrict the perturbation to features outside dilated
            ground-truth boxes. Off by default because the directions were
            measured from whole images.
        coeff_mode: ``'worst'`` takes the ascent step; ``'random'`` draws an
            isotropic coefficient vector at the same budget instead, which
            keeps the bank and the budget and removes only the adversary.
    """

    def __init__(self,
                 bank_path: str,
                 num_directions: int = 8,
                 shift_norm: float = 100.0,
                 loss_weight: float = 0.5,
                 warmup_iters: int = 1000,
                 context_only: bool = False,
                 box_dilation: float = 0.15,
                 coeff_mode: str = 'worst',
                 **kwargs) -> None:
        super().__init__(**kwargs)
        assert coeff_mode in ('worst', 'random'), coeff_mode
        self.coeff_mode = coeff_mode

        bank = np.load(bank_path, allow_pickle=True)
        names = [str(n) for n in bank['names']]
        order = [str(n) for n in bank['greedy']]
        # Greedy order first, then whatever is left, so num_directions larger
        # than the greedy list still resolves.
        ranked = order + [n for n in names if n not in order]
        keep = [names.index(n) for n in ranked[:num_directions]]

        directions = bank['directions'][keep].astype(np.float32)
        directions /= np.linalg.norm(directions, axis=1, keepdims=True)
        self.register_buffer('unit_directions',
                             torch.from_numpy(directions), persistent=False)
        self.register_buffer('style_std',
                             torch.from_numpy(bank['style_std'].astype(np.float32)),
                             persistent=False)

        self.direction_names = ranked[:num_directions]
        self.num_directions = len(keep)
        self.shift_norm = shift_norm
        self.loss_weight = loss_weight
        self.warmup_iters = warmup_iters
        self.context_only = context_only
        self.box_dilation = box_dilation
        self._step = 0
        self._inner_scale = 2.0 ** 8
        self._inner_good = 0
        self._fell_back = False

    def _style_delta(self, coeff: Tensor) -> Tensor:
        """Map subspace coefficients to a per-level (mean, std) delta.

        The bank lives in standardised style space, so the combination is
        rescaled by the source std to land back in feature units. The map is
        linear, which keeps it differentiable at the origin and lets the clean
        pass be recovered exactly at zero coefficients.
        """
        delta = coeff @ self.unit_directions.to(coeff.dtype)
        delta = delta * self.style_std.to(coeff.dtype)
        num_levels = delta.numel() // (2 * self.bb_channels)
        return delta.view(num_levels, 2, self.bb_channels)

    @property
    def bb_channels(self) -> int:
        return self.style_std.numel() // 8

    def _perturb(self, feats: Sequence[Tensor], coeff: Tensor,
                 batch_data_samples) -> List[Tensor]:
        delta = self._style_delta(coeff)
        masks = (context_masks(feats, batch_data_samples, self.box_dilation)
                 if self.context_only else [None] * len(feats))
        out = []
        for level, (feat, mask) in enumerate(zip(feats, masks)):
            mean = feat.mean(dim=(2, 3), keepdim=True)
            std = feat.std(dim=(2, 3), keepdim=True).clamp_min(1e-6)
            d_mean = delta[level, 0].view(1, -1, 1, 1).to(feat.dtype)
            d_std = delta[level, 1].view(1, -1, 1, 1).to(feat.dtype)
            # A negative gain would flip the feature map, so the scale is
            # floored well above zero.
            scale = (1.0 + d_std / std).clamp_min(0.1)
            shifted = (feat - mean) * scale + mean + d_mean
            out.append(shifted if mask is None else feat + mask * (shifted - feat))
        return out

    def _loss_from_backbone(self, feats: Sequence[Tensor],
                            batch_data_samples) -> Dict[str, Tensor]:
        head_inputs = self.forward_transformer(self.neck(feats),
                                               batch_data_samples)
        return self.bbox_head.loss(**head_inputs,
                                   batch_data_samples=batch_data_samples)

    @staticmethod
    def _total(losses: Dict[str, Tensor]) -> Tensor:
        return sum(v for k, v in losses.items() if 'loss' in k)

    def _inner_grad(self, risk: Tensor, coeff: Tensor) -> Tensor:
        """Gradient of the risk with respect to the subspace coefficients.

        Autocast keeps the backward in fp16, where a fixed loss scale does not
        work across training: early on the risk is near 50 and a large scale
        overflows, later it falls below 10 and a small one underflows. The
        scale therefore adapts the way a grad scaler does, halving on a
        non-finite result and drifting back up when things are calm.
        """
        for _ in range(4):
            grad = torch.autograd.grad(
                risk * self._inner_scale, coeff, retain_graph=True)[0]
            if torch.isfinite(grad).all() and grad.abs().sum() > 0:
                self._inner_good += 1
                if self._inner_good >= 50:
                    self._inner_scale = min(self._inner_scale * 2.0, 2.0 ** 16)
                    self._inner_good = 0
                return grad
            self._inner_scale = max(self._inner_scale / 8.0, 1.0)
            self._inner_good = 0
        return grad

    def _worst_coefficients(self, grad: Tensor) -> Tensor:
        """Normalised ascent step, rescaled so the budget is exact.

        The directions are unit length but not orthogonal, so a unit
        coefficient vector does not give a unit shift. Rescaling by the
        realised norm keeps the budget interpretable as a distance in the same
        units as the measured domain shifts.
        """
        norm = grad.norm()
        self._fell_back = bool(not torch.isfinite(norm) or norm == 0)
        if self._fell_back:
            grad = torch.randn_like(grad)
            norm = grad.norm()
        coeff = grad / norm.clamp_min(1e-12)
        realised = (coeff @ self.unit_directions.to(coeff.dtype)).norm()
        return coeff * (self.shift_norm / realised.clamp_min(1e-12))

    def loss(self, batch_inputs: Tensor, batch_data_samples) -> Dict[str, Tensor]:
        with torch.no_grad():
            backbone_feats = detach_everything(self.backbone(batch_inputs))

        self._step += 1
        if self._step <= self.warmup_iters:
            return self._loss_from_backbone(backbone_feats, batch_data_samples)

        # Zero coefficients reproduce the clean features exactly while keeping
        # a differentiable path, so the ascent direction comes free of a third
        # forward pass.
        coeff = backbone_feats[0].new_zeros(self.num_directions,
                                            requires_grad=True)
        clean_losses = self._loss_from_backbone(
            self._perturb(backbone_feats, coeff, batch_data_samples),
            batch_data_samples)
        clean_risk = self._total(clean_losses)

        if self.coeff_mode == 'random':
            grad = torch.randn_like(coeff)
        else:
            grad = self._inner_grad(clean_risk, coeff)
        with torch.no_grad():
            worst = self._worst_coefficients(grad.float()).to(coeff.dtype)

        worst_losses = self._loss_from_backbone(
            self._perturb(backbone_feats, worst, batch_data_samples),
            batch_data_samples)
        worst_risk = self._total(worst_losses)

        clean_losses['loss_dirbank'] = self.loss_weight * worst_risk
        detached_clean = clean_risk.detach().clamp_min(1e-6)
        clean_losses['dirbank_risk'] = worst_risk.detach()
        clean_losses['dirbank_risk_gap'] = (
            (worst_risk.detach() - detached_clean) / detached_clean)
        clean_losses['dirbank_coeff_absmax'] = worst.detach().abs().max()
        clean_losses['dirbank_fallback'] = detached_clean.new_tensor(
            float(self._fell_back))
        return clean_losses
