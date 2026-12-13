"""Exp A — deeppyr 4ep diagnostic (1 GPU, matched to baseline_4ep).

Only change vs baseline_4ep: backbone out_indices=[20,21,22,23] (deep pyramid).
Effective batch / LR aligned with work_dirs/baseline_4ep:
  1 GPU, train batch_size=4, accumulative_counts=4 → effective 16,
  AdamW lr=1e-4, no warmup, no LR decay for 4 epochs, AMP.
"""
_base_ = ['./dinov2_freeze_dinohead_bs2x8_sdgod.py']

model = dict(backbone=dict(out_indices=[20, 21, 22, 23]))

# Match baseline_4ep dumped AmpOptimWrapper (ran with --amp).
optim_wrapper = dict(
    type='AmpOptimWrapper',
    optimizer=dict(type='AdamW', lr=0.0001, weight_decay=0.0001),
    clip_grad=dict(max_norm=0.1, norm_type=2),
    accumulative_counts=4,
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
# Same as source base: batch 4. auto_scale_lr base=16 → scale factor 1 on 1 GPU.
auto_scale_lr = dict(base_batch_size=16, enable=False)
work_dir = 'work_dirs/deeppyr_4ep'
