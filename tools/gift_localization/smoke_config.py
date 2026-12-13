_base_ = '../../configs/cauvis/gift_localization_12ep.py'

train_cfg = dict(_delete_=True, type='IterBasedTrainLoop', max_iters=2, val_interval=3)
val_cfg = None
val_dataloader = None
val_evaluator = None
param_scheduler = []
train_dataloader = dict(num_workers=0, persistent_workers=False,
                        dataset=dict(ann_file='mini_train4.txt'))
default_hooks = dict(logger=dict(interval=1),
                     checkpoint=dict(interval=99, save_last=False))
