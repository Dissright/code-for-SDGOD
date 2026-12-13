_base_ = ['../_base_/datasets/Sdgod_flat.py', '../_base_/default_runtime.py',
          '../_base_/models/dinov2_dinohead.py']

custom_imports = dict(imports=['gift_localization', 'gift_localization_data'], allow_failed_imports=False)

model = dict(
    type='GIFTLocalizationDINO', num_queries=900,
    backbone=dict(type='GIFTDINOv2', init_cfg=None),
    bbox_head=dict(num_classes=7),
    consistency='local', consistency_weight=1., max_positions=64,
    teacher_iou=.35,
)
load_from = '../GIFT/weights/gift_detr_dwd.pth'
train_dataloader = dict(batch_size=1, num_workers=2, drop_last=True,
                        batch_sampler=None, dataset=dict(type='GIFTLocalizationDataset'))

# Training validation uses aligned source-only views. The optional official test
# entry point uses the four full target splits with a batch size of one.
val_dataloader = dict(
    batch_size=1, num_workers=2,
    dataset=dict(datasets=[
        dict(type='GIFTLocalizationDataset', data_root='work_dirs/pseudo_val/',
             ann_file=f'{view}/VOC2007/ImageSets/Main/val.txt',
             data_prefix=dict(sub_data_root=f'{view}/VOC2007/'),
             filter_cfg=dict(filter_empty_gt=True, min_size=32, bbox_min_size=32),
             pipeline=_base_.test_pipeline)
        for view in ('clean','jpeg','color_cast')
    ]))
val_evaluator = dict(dataset_keys=['clean','jpeg','color_cast'])
# Copy resolved definitions so validation overrides cannot leak into final test.
test_dataloader = dict(batch_size=1, num_workers=2,
                       dataset=dict(datasets=[dict(item, type='GIFTLocalizationDataset')
                                              for item in _base_.test_dataloader.dataset.datasets[1:]]))
test_evaluator = dict(dataset_keys=['daytime_foggy','dusk_rainy','night_rainy','Night-Sunny'])

optim_wrapper = dict(
    type='AmpOptimWrapper', loss_scale=dict(init_scale=512), accumulative_counts=1,
    optimizer=dict(type='AdamW', lr=.00005, weight_decay=.0001),
    clip_grad=dict(max_norm=.1, norm_type=2),
    paramwise_cfg=dict(custom_keys={'backbone':dict(lr_mult=.1)}),
)
train_cfg = dict(type='EpochBasedTrainLoop', max_epochs=12, val_interval=4)
val_cfg = dict(type='ValLoop')
test_cfg = dict(type='TestLoop')
param_scheduler = [dict(type='MultiStepLR', by_epoch=True,
                        begin=0, end=12, milestones=[11], gamma=.1)]
randomness = dict(seed=1201)
default_hooks = dict(checkpoint=dict(interval=4, max_keep_ckpts=2))
auto_scale_lr = dict(enable=False, base_batch_size=16)
