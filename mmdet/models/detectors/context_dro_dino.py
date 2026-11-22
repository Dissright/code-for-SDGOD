"""Context-only feature-space DRO for a frozen DINOv2 + DINO detector.

The module is training-only. It preserves features inside dilated ground-truth
boxes and adversarially modulates only the remaining context features. A
single environment code is shared by all images in a batch, making the learned
perturbation a virtual environment rather than per-image noise.
"""

from typing import Dict, List, Optional, Sequence, Tuple

import math

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from mmdet.registry import MODELS

from .frozendino import FrozenDINO


class _ReverseGradient(torch.autograd.Function):
    """Identity forward with a reversed gradient for the environment player."""

    @staticmethod
    def forward(ctx, tensor: Tensor) -> Tensor:
        return tensor.view_as(tensor)

    @staticmethod
    def backward(ctx, grad_output: Tensor) -> Tuple[Tensor]:
        return (-grad_output, )


def reverse_gradient(tensor: Tensor) -> Tensor:
    return _ReverseGradient.apply(tensor)


def context_masks(feats: Sequence[Tensor], batch_data_samples,
                  box_dilation: float) -> List[Tensor]:
    """Return 1 outside dilated GT boxes and 0 on protected features."""
    input_h, input_w = batch_data_samples[0].batch_input_shape
    masks = []
    for feat in feats:
        batch_size, _, feat_h, feat_w = feat.shape
        mask = feat.new_ones((batch_size, 1, feat_h, feat_w))
        scale_x, scale_y = feat_w / input_w, feat_h / input_h
        for image_index, sample in enumerate(batch_data_samples):
            boxes = sample.gt_instances.bboxes
            boxes = boxes.tensor if hasattr(boxes, 'tensor') else boxes
            for box in boxes:
                x1, y1, x2, y2 = box[:4]
                box_w, box_h = x2 - x1, y2 - y1
                x1 = int(torch.floor((x1 - box_dilation * box_w) * scale_x).item())
                y1 = int(torch.floor((y1 - box_dilation * box_h) * scale_y).item())
                x2 = int(torch.ceil((x2 + box_dilation * box_w) * scale_x).item())
                y2 = int(torch.ceil((y2 + box_dilation * box_h) * scale_y).item())
                x1, x2 = max(0, x1), min(feat_w, x2)
                y1, y2 = max(0, y1), min(feat_h, y2)
                if x2 > x1 and y2 > y1:
                    mask[image_index, :, y1:y2, x1:x2] = 0
        masks.append(mask)
    return masks


class ContextEnvironment(nn.Module):
    """Generates a batch-shared affine context perturbation at each FPN level."""

    def __init__(self,
                 num_levels: int = 4,
                 channels: int = 256,
                 code_dim: int = 16,
                 num_envs: int = 1,
                 max_scale: float = 0.15,
                 max_shift: float = 0.10,
                 box_dilation: float = 0.15) -> None:
        super().__init__()
        self.num_levels = num_levels
        self.channels = channels
        self.max_scale = max_scale
        self.max_shift = max_shift
        self.box_dilation = box_dilation
        self.environment_codes = nn.Parameter(
            torch.empty(num_envs, code_dim))
        self.code_to_affine = nn.Linear(
            code_dim, num_levels * channels * 2, bias=True)
        nn.init.normal_(self.environment_codes, std=0.02)
        nn.init.normal_(self.code_to_affine.weight, std=0.02)
        nn.init.zeros_(self.code_to_affine.bias)

    @staticmethod
    def _boxes(sample) -> Tensor:
        boxes = sample.gt_instances.bboxes
        return boxes.tensor if hasattr(boxes, 'tensor') else boxes

    def _context_masks(self, feats: Sequence[Tensor],
                       batch_data_samples) -> List[Tensor]:
        return context_masks(feats, batch_data_samples, self.box_dilation)

    def forward(self, feats: Sequence[Tensor], batch_data_samples,
                environment_index: int,
                random_affine: bool = False) -> Tuple[Tensor, ...]:
        if len(feats) != self.num_levels:
            raise ValueError(
                f'Expected {self.num_levels} feature levels, got {len(feats)}.')

        if random_affine:
            # This is the non-adversarial control: each coefficient is sampled
            # independently inside the same bounds as the learned environment.
            affine = feats[0].new_empty(
                self.num_levels, 2, self.channels).uniform_(-1.0, 1.0)
            gamma = affine[:, 0] * self.max_scale
            beta = affine[:, 1] * self.max_shift
        else:
            # Reverse gradients only for the environment player. Detector
            # parameters still minimize the loss through perturbed features.
            affine = reverse_gradient(
                self.code_to_affine(self.environment_codes[environment_index]))
            affine = affine.view(self.num_levels, 2, self.channels)
            gamma = torch.tanh(affine[:, 0]) * self.max_scale
            beta = torch.tanh(affine[:, 1]) * self.max_shift
        masks = self._context_masks(feats, batch_data_samples)
        perturbed_feats = []
        for level, (feat, mask) in enumerate(zip(feats, masks)):
            level_gamma = gamma[level].view(1, -1, 1, 1)
            level_beta = beta[level].view(1, -1, 1, 1)
            feature_std = feat.detach().std(
                dim=(2, 3), keepdim=True).clamp_min(1e-6)
            perturbation = mask * (
                feat * level_gamma + level_beta * feature_std)
            perturbed_feats.append(feat + perturbation)

        delta_energy = torch.stack([
            (perturbed - feat).float().square().mean().sqrt() /
            feat.detach().float().square().mean().sqrt().clamp_min(1e-6)
            for feat, perturbed in zip(feats, perturbed_feats)
        ]).mean()
        self.last_diagnostics = {
            'context_gamma_mean': gamma.detach().mean(),
            'context_gamma_std': gamma.detach().std(),
            'context_gamma_abs_max': gamma.detach().abs().max(),
            # Beta is expressed in units of each feature map's spatial std.
            'context_beta_mean': beta.detach().mean(),
            'context_beta_std': beta.detach().std(),
            'context_beta_abs_max': beta.detach().abs().max(),
            'context_feature_rel_l2': delta_energy.detach(),
        }
        if not random_affine:
            code = self.environment_codes[environment_index].detach()
            self.last_diagnostics.update({
                'context_code_mean': code.mean(),
                'context_code_std': code.std(),
                'context_code_abs_max': code.abs().max(),
            })
        return tuple(perturbed_feats)


@MODELS.register_module()
class ContextDRODINO(FrozenDINO):
    """FrozenDINO trained against object-preserving worst context features."""

    def __init__(self,
                 context_dro: Dict = None,
                 context_loss_weight: float = 0.5,
                 warmup_iters: int = 1000,
                 context_mode: str = 'learned',
                 **kwargs) -> None:
        super().__init__(**kwargs)
        context_dro = {} if context_dro is None else context_dro
        self.context_environment = ContextEnvironment(**context_dro)
        self.context_loss_weight = context_loss_weight
        self.warmup_iters = warmup_iters
        if context_mode not in ('learned', 'random', 'double_clean'):
            raise ValueError(f'Unsupported context_mode: {context_mode}')
        self.context_mode = context_mode
        if context_mode != 'learned':
            for parameter in self.context_environment.parameters():
                parameter.requires_grad_(False)
        self._context_dro_step = 0

    def _loss_from_features(self, img_feats: Sequence[Tensor],
                            batch_data_samples) -> Dict[str, Tensor]:
        head_inputs = self.forward_transformer(img_feats, batch_data_samples)
        return self.bbox_head.loss(
            **head_inputs, batch_data_samples=batch_data_samples)

    @staticmethod
    def _sum_detection_losses(losses: Dict[str, Tensor]) -> Tensor:
        return sum(value for name, value in losses.items() if 'loss' in name)

    def loss(self, batch_inputs: Tensor, batch_data_samples) -> Dict[str, Tensor]:
        img_feats = self.extract_feat(batch_inputs)
        clean_losses = self._loss_from_features(img_feats, batch_data_samples)
        self._context_dro_step += 1
        if self._context_dro_step <= self.warmup_iters:
            return clean_losses

        clean_risk = self._sum_detection_losses(clean_losses)
        if self.context_mode == 'double_clean':
            # Exact L_clean + lambda * L_clean control. Reusing the tensor is
            # intentional: this isolates gradient rescaling from perturbation
            # and from stochasticity in a second DINO loss construction.
            clean_losses['loss_context_dro'] = (
                self.context_loss_weight * clean_risk)
            clean_losses['context_dro_risk'] = clean_risk.detach()
            clean_losses['context_clean_ratio'] = clean_risk.detach().new_ones(())
            clean_losses['context_risk_gap'] = clean_risk.detach().new_zeros(())
            return clean_losses

        candidate_losses = []
        candidate_diagnostics = []
        for environment_index in range(
                self.context_environment.environment_codes.size(0)):
            perturbed_feats = self.context_environment(
                img_feats, batch_data_samples, environment_index,
                random_affine=self.context_mode == 'random')
            candidate_losses.append(self._sum_detection_losses(
                self._loss_from_features(perturbed_feats, batch_data_samples)))
            candidate_diagnostics.append(
                self.context_environment.last_diagnostics.copy())
        candidate_losses = torch.stack(candidate_losses)
        worst_context_loss, worst_index = candidate_losses.max(dim=0)
        clean_losses['loss_context_dro'] = (
            self.context_loss_weight * worst_context_loss)
        clean_losses['context_dro_risk'] = worst_context_loss.detach()
        clean_risk_detached = clean_risk.detach()
        clean_losses['context_clean_ratio'] = (
            worst_context_loss.detach() /
            clean_risk_detached.clamp_min(1e-6))
        clean_losses['context_risk_gap'] = (
            (worst_context_loss.detach() - clean_risk_detached) /
            clean_risk_detached.clamp_min(1e-6))
        selected = candidate_diagnostics[int(worst_index.detach().item())]
        clean_losses.update(selected)
        return clean_losses


class ContextGenerator(nn.Module):
    """Amortized worst-context generator.

    Replaces the enumerate-and-max environment bank. A single conditional
    generator emits one perturbation per image, so the cost is one extra
    detector pass regardless of how large the environment family is.

    Three properties matter, each fixing a measured failure of the enumerated
    version. The perturbation is conditioned on the image's own context
    statistics, so a fixed global offset cannot be memorised away. It is
    spatially structured through `num_modes` low-resolution modulation maps,
    because per-channel statistics alone do not explain which target domains
    are hard. And its strength is one explicit learnable scalar per budget
    rather than a saturating tanh: the modes are exactly L1-normalised and
    then scaled by a gate, so the adversary starts at a known fraction of the
    budget and has to earn its way up. The enumerated version instead pinned a
    tanh at its boundary and lost the gradient that would have let it adapt.
    """

    def __init__(self,
                 num_levels: int = 4,
                 channels: int = 256,
                 num_modes: int = 4,
                 spatial_size: int = 8,
                 code_dim: int = 32,
                 hidden_dim: int = 128,
                 max_scale: float = 0.08,
                 max_shift: float = 0.12,
                 init_strength: float = 0.5,
                 init_scale: float = 0.02,
                 box_dilation: float = 0.15) -> None:
        super().__init__()
        self.num_levels = num_levels
        self.channels = channels
        self.num_modes = num_modes
        self.spatial_size = spatial_size
        self.max_scale = max_scale
        self.max_shift = max_shift
        self.init_strength = init_strength
        self.init_scale = init_scale
        self.box_dilation = box_dilation

        self.encoder = nn.Sequential(
            nn.Linear(2 * channels, hidden_dim), nn.GELU(),
            nn.Linear(hidden_dim, code_dim), nn.GELU(),
            nn.LayerNorm(code_dim))
        self.to_affine = nn.Linear(
            code_dim, num_levels * 2 * num_modes * channels)
        self.to_spatial = nn.Linear(
            code_dim, num_levels * num_modes * spatial_size ** 2)
        # Strength lives here, not in the head initialisation, so that the
        # starting perturbation is a stated fraction of the budget instead of
        # whatever the random init happens to produce.
        self.gain_gate = nn.Parameter(torch.empty(1))
        self.shift_gate = nn.Parameter(torch.empty(1))
        self.reset_head_parameters()

    def reset_head_parameters(self,
                              init_scale: Optional[float] = None) -> None:
        """Re-initialise the heads. `init_scale` now only sets the initial
        perturbation *direction*; its magnitude comes from the gates."""
        scale = self.init_scale if init_scale is None else init_scale
        for layer in (self.to_affine, self.to_spatial):
            nn.init.normal_(layer.weight, std=scale)
            nn.init.zeros_(layer.bias)
        strength = min(max(self.init_strength, 1e-4), 1 - 1e-4)
        logit = math.log(strength / (1.0 - strength))
        nn.init.constant_(self.gain_gate, logit)
        nn.init.constant_(self.shift_gate, logit)

    @staticmethod
    def _context_stats(feat: Tensor, mask: Tensor) -> Tensor:
        """Per-image mean and std of the context region, detached."""
        feat = feat.detach()
        denom = mask.sum(dim=(2, 3)).clamp_min(1.0)
        mean = (feat * mask).sum(dim=(2, 3)) / denom
        second = ((feat ** 2) * mask).sum(dim=(2, 3)) / denom
        std = (second - mean ** 2).clamp_min(1e-6).sqrt()
        return torch.cat([mean, std], dim=1)

    @staticmethod
    def _normalise(value: Tensor, budget: float, gate: Tensor) -> Tensor:
        """Split direction from magnitude.

        The modes are exactly L1-normalised over the mode axis and rescaled to
        `budget * gate`. Because the modulation maps lie in (0, 1), the
        realised per-channel effect is then bounded by `budget * gate`
        everywhere, while the head is left free to choose only the direction.
        Clipping instead of normalising would leave the magnitude a function
        of the initialisation scale, which is how the first version ended up
        perturbing at 0.0002 of a feature std against a 0.45 budget.
        """
        total = value.abs().sum(dim=2, keepdim=True).clamp_min(1e-6)
        return value / total * (budget * gate)

    def forward(self, feats: Sequence[Tensor],
                batch_data_samples) -> Tuple[Tensor, ...]:
        if len(feats) != self.num_levels:
            raise ValueError(
                f'Expected {self.num_levels} feature levels, got {len(feats)}.')

        masks = context_masks(feats, batch_data_samples, self.box_dilation)
        code = self.encoder(self._context_stats(feats[-1], masks[-1]))

        # Reversing here puts every generator parameter on gradient ascent,
        # while the detector still descends the same loss through the
        # perturbed features.
        affine = reverse_gradient(self.to_affine(code))
        spatial = reverse_gradient(self.to_spatial(code))
        gain_gate = torch.sigmoid(reverse_gradient(self.gain_gate))
        shift_gate = torch.sigmoid(reverse_gradient(self.shift_gate))

        batch_size = code.shape[0]
        affine = affine.view(batch_size, self.num_levels, 2, self.num_modes,
                             self.channels)
        gain = self._normalise(affine[:, :, 0], self.max_scale, gain_gate)
        shift = self._normalise(affine[:, :, 1], self.max_shift, shift_gate)
        # Sigmoid rather than tanh: the maps start near 0.5 everywhere, so the
        # perturbation begins spatially uniform at half strength and grows its
        # own structure, and staying in (0, 1) preserves the budget bound.
        spatial = torch.sigmoid(spatial).view(batch_size, self.num_levels,
                                              self.num_modes,
                                              self.spatial_size,
                                              self.spatial_size)
        self.last_gain_gate = gain_gate.detach().reshape(())
        self.last_shift_gate = shift_gate.detach().reshape(())

        perturbed_feats = []
        for level, (feat, mask) in enumerate(zip(feats, masks)):
            weight = F.interpolate(
                spatial[:, level], size=feat.shape[-2:], mode='bilinear',
                align_corners=False)
            level_gain = torch.einsum('bmhw,bmc->bchw', weight, gain[:, level])
            level_shift = torch.einsum('bmhw,bmc->bchw', weight, shift[:, level])
            feature_std = feat.detach().std(
                dim=(2, 3), keepdim=True).clamp_min(1e-6)
            perturbation = mask * (feat * level_gain
                                   + level_shift * feature_std)
            perturbed_feats.append(feat + perturbation)
        return tuple(perturbed_feats)


@MODELS.register_module()
class ContextDROv2DINO(FrozenDINO):
    """FrozenDINO trained against an amortized worst-context generator."""

    def __init__(self,
                 context_generator: Dict = None,
                 context_loss_weight: float = 0.2,
                 warmup_iters: int = 1000,
                 **kwargs) -> None:
        super().__init__(**kwargs)
        self.context_generator = ContextGenerator(
            **({} if context_generator is None else context_generator))
        self.context_loss_weight = context_loss_weight
        self.warmup_iters = warmup_iters
        self._context_step = 0

    def _loss_from_features(self, img_feats: Sequence[Tensor],
                            batch_data_samples) -> Dict[str, Tensor]:
        head_inputs = self.forward_transformer(img_feats, batch_data_samples)
        return self.bbox_head.loss(
            **head_inputs, batch_data_samples=batch_data_samples)

    @staticmethod
    def _sum_detection_losses(losses: Dict[str, Tensor]) -> Tensor:
        return sum(value for name, value in losses.items() if 'loss' in name)

    def loss(self, batch_inputs: Tensor,
             batch_data_samples) -> Dict[str, Tensor]:
        img_feats = self.extract_feat(batch_inputs)
        losses = self._loss_from_features(img_feats, batch_data_samples)
        self._context_step += 1
        if self._context_step <= self.warmup_iters:
            return losses

        clean_risk = self._sum_detection_losses(losses).detach()
        perturbed_feats = self.context_generator(img_feats, batch_data_samples)
        context_risk = self._sum_detection_losses(
            self._loss_from_features(perturbed_feats, batch_data_samples))

        losses['loss_context_dro'] = self.context_loss_weight * context_risk
        losses['context_dro_risk'] = context_risk.detach()
        # Primary diagnostic: how much harder the worst context actually is,
        # as a fraction of the clean risk. It stayed within +-0.5% for the
        # enumerated version, which is why that version was a no-op.
        losses['context_risk_gap'] = (
            (context_risk.detach() - clean_risk) / clean_risk.clamp_min(1e-6))
        # Fraction of the budget the adversary has actually claimed. Starts at
        # init_strength and should drift up; if it saturates at 1.0 the budget
        # is the binding constraint and can be raised.
        losses['context_gain_gate'] = self.context_generator.last_gain_gate
        losses['context_shift_gate'] = self.context_generator.last_shift_gate
        return losses
