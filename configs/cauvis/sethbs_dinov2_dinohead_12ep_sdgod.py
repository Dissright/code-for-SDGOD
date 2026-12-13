"""SET-HBS, full 12-epoch schedule, compared against work_dirs/baseline_12ep.

Same model and optimiser as the 4-epoch run (batch 2, accum 8, effective 16).
Schedule matches baseline_12ep: 12 epochs, LR x0.1 at epoch 11.
baseline_12ep was trained without AMP and with batch 4 x accum 4.
"""
_base_ = ['./sethbs_dinov2_dinohead_4ep_sdgod.py']

max_epochs = 12
train_cfg = dict(type='EpochBasedTrainLoop', max_epochs=max_epochs,
                 val_interval=12)
param_scheduler = [
    dict(
        type='MultiStepLR',
        begin=0,
        end=max_epochs,
        by_epoch=True,
        milestones=[11],
        gamma=0.1),
]
work_dir = 'work_dirs/sethbs_12ep'
