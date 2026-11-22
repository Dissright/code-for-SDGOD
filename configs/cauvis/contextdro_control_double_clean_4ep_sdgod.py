"""Four-epoch control for the extra gradient contributed by a second loss."""

_base_ = ['./contextdro_dinov2_dinohead_bs2x8_sdgod.py']

model = dict(context_mode='double_clean')
randomness = dict(seed=0)

max_epochs = 4
train_cfg = dict(type='EpochBasedTrainLoop', max_epochs=max_epochs)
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
work_dir = 'work_dirs/contextdro_control_double_clean_4ep'
