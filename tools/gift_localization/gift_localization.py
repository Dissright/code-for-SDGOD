"""Paired source-view training for GIFT with dense box consistency."""
from contextlib import contextmanager

import torch
import torch.nn.functional as F

from mmdet.models.detectors.dino import DINO
from mmdet.registry import MODELS
from mmdet.structures.bbox import bbox_cxcywh_to_xyxy, bbox_overlaps


@contextmanager
def teacher_mode(model):
    """Disable stochastic layers and restore their previous mode after the teacher pass."""
    states = [(module, module.training) for module in model.modules()]
    model.eval()
    try:
        yield
    finally:
        for module, training in states:
            module.training = training


@MODELS.register_module()
class GIFTLocalizationDINO(DINO):
    def __init__(self, *, consistency='off', consistency_weight=1.,
                 max_positions=64, teacher_iou=.35, **kwargs):
        super().__init__(**kwargs)
        if consistency not in ('off', 'global', 'local'):
            raise ValueError(f'Unknown consistency mode {consistency}')
        if max_positions < 1:
            raise ValueError('max_positions must be positive')
        self.consistency = consistency
        self.consistency_weight = consistency_weight
        self.max_positions = max_positions
        self.teacher_iou = teacher_iou

    def perturb(self, inputs):
        """Appearance-only perturbations shared by all three experiments."""
        perturbed = inputs.clone()
        strength = torch.rand((len(inputs), 4), device=inputs.device)
        for i, draw in enumerate(strength):
            a, b, c, d = draw
            if a < .25:
                continue
            x = inputs[i:i+1]
            if b < 1/3:
                pad = 1 if c < .5 else 2
                blurred = F.avg_pool2d(F.pad(x, (pad,) * 4, mode='reflect'),
                                       2 * pad + 1, stride=1)
                x = torch.lerp(x, blurred, .4 + .6 * d)
            elif b < 2/3:
                center = x.mean(dim=(-1,-2), keepdim=True)
                x = center + (.45 + .5 * c) * (x - center) + .7 * (d - .5)
            else:
                x = x + (.035 + .115 * c) * torch.randn_like(x)
            perturbed[i] = x[0]
        return perturbed

    def encode(self, inputs, samples):
        encoder_args, decoder_args = self.pre_transformer(self.extract_feat(inputs), samples)
        return self.forward_encoder(**encoder_args), decoder_args

    def level_proposals(self, encoder):
        """The third input level comes from ViT block index 15 and has a 40×40 grid."""
        shapes = encoder['spatial_shapes']
        start, length = (int(v) for v in (shapes[:2].prod(1).sum(), shapes[2].prod()))
        memory, priors = self.gen_encoder_output_proposals(
            encoder['memory'], encoder['memory_mask'], shapes)
        return memory[:,start:start+length], priors[:,start:start+length], shapes[2]

    def sample_positions(self, priors, boxes, shape, samples):
        valid = priors.isfinite().all(-1)
        centers = priors[...,:2].sigmoid()
        cell = 1 / shape.flip(0).to(device=priors.device, dtype=torch.float32)
        counts = []
        chosen = []
        for index, sample in enumerate(samples):
            gt = sample.gt_instances.bboxes
            if hasattr(gt, 'tensor'):
                gt = gt.tensor
            h, w = sample.img_shape[:2]
            gt = gt.float() / priors.new_tensor([w,h,w,h])
            overlap = bbox_overlaps(bbox_cxcywh_to_xyxy(boxes[index]), gt)
            quality = overlap.amax(1) if len(gt) else torch.zeros_like(valid[index], dtype=torch.float32)
            reliable = valid[index] & (quality >= self.teacher_iou)
            # Include a one-cell halo so a sub-cell object can still select a position.
            pos = centers[index,:,None,:]
            spatial = ((pos >= gt[None,:,:2]-cell) & (pos <= gt[None,:,2:]+cell)).all(-1).any(1)
            local = reliable & spatial
            count = min(int(local.sum()), self.max_positions)
            pool = local if self.consistency == 'local' else reliable
            indices = pool.nonzero().flatten()
            picked = indices[torch.randperm(len(indices),device=indices.device)[:count]]
            chosen.append(picked)
            counts.append(spatial[picked].sum())
        return chosen, torch.stack(counts)

    @torch.no_grad()
    def clean_targets(self, clean, samples):
        # Keep no-grad weights out of the student's AMP parameter cache.
        with teacher_mode(self), torch.cuda.amp.autocast(enabled=False):
            encoder, _ = self.encode(clean.float(), samples)
            mem, priors, shape = self.level_proposals(encoder)
            reg = self.bbox_head.reg_branches[self.decoder.num_layers]
            boxes = (reg(mem).float() + priors.float()).sigmoid()
            indices, near = self.sample_positions(priors, boxes, shape, samples)
            targets = [boxes[i,q] for i,q in enumerate(indices)]
        return indices, near, targets

    def loss(self, batch_inputs, batch_data_samples):
        distorted = self.perturb(batch_inputs)
        if self.consistency == 'off':
            return super().loss(distorted, batch_data_samples)
        indices, near, targets = self.clean_targets(batch_inputs,batch_data_samples)
        encoder, decoder_args = self.encode(distorted,batch_data_samples)
        selected, head_args = self.pre_decoder(**encoder,batch_data_samples=batch_data_samples)
        decoder_args.update(selected)
        head_args.update(self.forward_decoder(**decoder_args))
        losses = self.bbox_head.loss(**head_args,batch_data_samples=batch_data_samples)

        memory, priors, _ = self.level_proposals(encoder)
        reg = self.bbox_head.reg_branches[self.decoder.num_layers]
        penalties = []
        for i,(position,target) in enumerate(zip(indices,targets)):
            pred = (reg(memory[i,position]).float()+priors[i,position].float()).sigmoid()
            penalty = F.smooth_l1_loss(pred,target,beta=.02,reduction='sum')
            penalties.append(penalty / max(len(position),1))
        losses['loss_box_consistency'] = self.consistency_weight * torch.stack(penalties).mean()
        total = sum(map(len, indices))
        losses['consistency_positions'] = memory.new_tensor(total/len(indices), dtype=torch.float32)
        losses['consistency_local_fraction'] = near.sum().float() / max(total,1)
        return losses
