_base_ = ['../_base_/datasets/Sdgod_flat.py', '../_base_/default_runtime.py',
          '../_base_/models/dinov2_dinohead.py']

custom_imports = dict(
    imports=['gift_layer_fusion', 'gift_localization_data'],
    allow_failed_imports=False)

model = dict(
    type='AlignedGIFTDINO', num_queries=900,
    backbone=dict(type='AlignedGIFTBackbone', init_cfg=None,
                  fusion_mode='gated', fusion_rank=32),
    bbox_head=dict(num_classes=7),
)
load_from = '../GIFT/weights/gift_detr_dwd.pth'
train_dataloader = dict(
    batch_size=1, num_workers=2, drop_last=True, batch_sampler=None,
    dataset=dict(type='GIFTLocalizationDataset'))

# Source validation is separate from the official target test entry point.
val_dataloader = dict(
    batch_size=1, num_workers=2,
    dataset=dict(datasets=[
        dict(type='GIFTLocalizationDataset', data_root='work_dirs/pseudo_val/',
             ann_file=f'{view}/VOC2007/ImageSets/Main/val.txt',
             data_prefix=dict(sub_data_root=f'{view}/VOC2007/'),
             filter_cfg=dict(filter_empty_gt=True, min_size=32, bbox_min_size=32),
             pipeline=_base_.test_pipeline)
        for view in ('clean', 'defocus', 'jpeg', 'color_cast')
    ]))
val_evaluator = dict(dataset_keys=['clean', 'defocus', 'jpeg', 'color_cast'])
test_dataloader = dict(
    batch_size=1, num_workers=2,
    dataset=dict(datasets=[dict(item, type='GIFTLocalizationDataset')
                           for item in _base_.test_dataloader.dataset.datasets[1:]]))
test_evaluator = dict(dataset_keys=['daytime_foggy', 'dusk_rainy', 'night_rainy', 'Night-Sunny'])

optim_wrapper = dict(
    type='AmpOptimWrapper', loss_scale=dict(init_scale=512),
    optimizer=dict(type='AdamW', lr=0.0001, weight_decay=0.0001),
    clip_grad=dict(max_norm=1., norm_type=2),
)
train_cfg = dict(type='EpochBasedTrainLoop', max_epochs=1, val_interval=1)
val_cfg = dict(type='ValLoop')
test_cfg = dict(type='TestLoop')
param_scheduler = []
default_hooks = dict(checkpoint=dict(interval=1, max_keep_ckpts=2, save_optimizer=True))
randomness = dict(seed=1201)
auto_scale_lr = dict(enable=False, base_batch_size=16)
