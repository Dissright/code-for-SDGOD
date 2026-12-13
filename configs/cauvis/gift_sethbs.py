_base_ = ['../_base_/datasets/Sdgod_flat.py', '../_base_/default_runtime.py',
          '../_base_/models/dinov2_dinohead.py']

custom_imports = dict(
    imports=['gift_sethbs', 'gift_localization_data'], allow_failed_imports=False)

model = dict(
    type='DINO',
    backbone=dict(type='GIFTDINOv2'),
    bbox_head=dict(num_classes=7))

train_dataloader = dict(
    batch_size=1, num_workers=2, batch_sampler=None,
    dataset=dict(type='GIFTLocalizationDataset',
                 filter_cfg=dict(filter_empty_gt=False)))

val_dataloader = dict(
    batch_size=1, num_workers=2,
    dataset=dict(datasets=[dict(
        type='GIFTLocalizationDataset', data_root='work_dirs/pseudo_val/',
        ann_file='clean/VOC2007/ImageSets/Main/val.txt',
        data_prefix=dict(sub_data_root='clean/VOC2007/'),
        filter_cfg=dict(filter_empty_gt=True, min_size=32, bbox_min_size=32),
        pipeline=_base_.test_pipeline)]))
val_evaluator = dict(dataset_keys=['clean'])

test_dataloader = dict(
    batch_size=1, num_workers=2,
    dataset=dict(datasets=[dict(item, type='GIFTLocalizationDataset')
                           for item in _base_.test_dataloader.dataset.datasets[1:]]))
test_evaluator = dict(type='SETHBSTargetMetric',
                      dataset_keys=['daytime_foggy', 'dusk_rainy',
                                    'night_rainy', 'Night-Sunny'])

optim_wrapper = dict(
    type='AmpOptimWrapper', loss_scale=dict(init_scale=512), accumulative_counts=8,
    optimizer=dict(type='AdamW', lr=0.0001, weight_decay=0.0001),
    clip_grad=dict(max_norm=0.1, norm_type=2),
    paramwise_cfg=dict(custom_keys={'backbone': dict(lr_mult=0.1)}))
train_cfg = dict(type='EpochBasedTrainLoop', max_epochs=12, val_interval=4)
val_cfg = dict(type='ValLoop')
test_cfg = dict(type='TestLoop')
param_scheduler = [dict(type='MultiStepLR', begin=0, end=12, by_epoch=True,
                        milestones=[11], gamma=0.1)]
default_hooks = dict(checkpoint=dict(interval=1, max_keep_ckpts=2))
randomness = dict(seed=1201)
auto_scale_lr = dict(enable=False, base_batch_size=16)
