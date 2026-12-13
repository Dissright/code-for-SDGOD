"""Exp B — SET HBS plugin on FrozenDINO (4ep, 1 GPU).

Purpose: if HBS lifts source small-object AP but not target-domain small-
object AP → domain-shift small objects ≠ ordinary tiny-object detection;
if targets also rise → HBS is a usable method component.

Only training-time change vs baseline: model type FrozenDINOwithHBS (HBS aux
loss). Inference path == FrozenDINO. out_indices stay [7,11,15,23].
No API (adversarial perturbation). Batch/LR matched to baseline_4ep.
HBS ported from HuixinSun/SET fcos_set.py (DNResBlock + mask combine).
"""
_base_ = ['./dinov2_freeze_dinohead_bs2x8_sdgod.py']

model = dict(
    type='FrozenDINOwithHBS',
    hbs_cfg=dict(
        type='HierarchicalBackgroundSmoothing',
        in_channels=256,
        strides=(4, 8, 16, 32),  # DINOv2 simple pyramid after ChannelMapper
        reduction=4),
    # Official FCOS set_cfg.scale = 1.0
    hbs_loss_weight=1.0,
)

# Memory: HBS runs a second full DINO forward. Smoke peaked ~18 GiB at bs=2.
# Use bs=2 × accum=8 → still effective batch 16 (same as baseline_4ep).
train_dataloader = dict(batch_size=2)

optim_wrapper = dict(
    type='AmpOptimWrapper',
    optimizer=dict(type='AdamW', lr=0.0001, weight_decay=0.0001),
    clip_grad=dict(max_norm=0.1, norm_type=2),
    accumulative_counts=8,
    loss_scale='dynamic',
)

max_epochs = 4
train_cfg = dict(type='EpochBasedTrainLoop', max_epochs=max_epochs,
                 val_interval=4)
param_scheduler = [
    dict(
        type='MultiStepLR',
        begin=0,
        end=max_epochs,
        by_epoch=True,
        milestones=[],
        gamma=0.1),
]
val_cfg = None
val_dataloader = None
val_evaluator = None
default_hooks = dict(
    checkpoint=dict(type='CheckpointHook', interval=1, max_keep_ckpts=1))
auto_scale_lr = dict(base_batch_size=16, enable=False)
work_dir = 'work_dirs/sethbs_4ep'
