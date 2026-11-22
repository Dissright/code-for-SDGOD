"""Four-epoch baseline matched to ContextDRO's batch and schedule."""

_base_ = ['./dinov2_freeze_dinohead_bs2x8_sdgod.py']

train_dataloader = dict(batch_size=2)
optim_wrapper = dict(accumulative_counts=8)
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
work_dir = 'work_dirs/contextdro_control_baseline_4ep'
