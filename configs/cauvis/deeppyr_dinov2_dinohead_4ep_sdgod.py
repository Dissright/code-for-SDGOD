"""Frozen DINOv2 + DINO with every pyramid level taken from the deepest layers.

The default takes the stride-4 and stride-8 levels from blocks 7 and 11, the
blocks whose features break first under weather and night shift. This keeps
the same upsampling and head and only moves those levels to the last four
blocks. Four epochs without decay, matching the historical baseline_4ep run.
"""
_base_ = ['./dinov2_freeze_dinohead_bs2x8_sdgod.py']

model = dict(backbone=dict(out_indices=[20, 21, 22, 23]))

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
    checkpoint=dict(type='CheckpointHook', interval=1, max_keep_ckpts=2))
work_dir = 'work_dirs/deeppyr_4ep'
