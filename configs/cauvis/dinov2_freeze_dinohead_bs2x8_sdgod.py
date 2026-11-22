# Frozen DINOv2-L backbone + trainable DINO detector baseline.
_base_ = [
    '../_base_/datasets/Sdgod_flat.py',
    '../_base_/default_runtime.py',
    '../_base_/models/dinov2_dinohead.py',
]

img_scales = (640, 640)
train_pipeline = [
    dict(type='LoadImageFromFile', backend_args=None),
    dict(type='LoadAnnotations', with_bbox=True),
    dict(type='Resize', scale=img_scales, keep_ratio=False),
    dict(type='RandomFlip', prob=0.5),
    dict(type='PackDetInputs'),
]

train_dataloader = dict(
    batch_size=4,
    dataset=dict(
        filter_cfg=dict(filter_empty_gt=False), pipeline=train_pipeline))

model = dict(
    # FrozenDINO freezes only the backbone. The neck, transformer encoder and
    # decoder, queries, and DINOHead remain trainable.
    type='FrozenDINO',
    num_queries=900,
    bbox_head=dict(num_classes=7),
)

optim_wrapper = dict(
    type='OptimWrapper',
    optimizer=dict(type='AdamW', lr=0.0001, weight_decay=0.0001),
    clip_grad=dict(max_norm=0.1, norm_type=2),
    # One 4-image GPU batch x 4 accumulation steps = effective batch size 16.
    accumulative_counts=4,
)

max_epochs = 12
train_cfg = dict(
    type='EpochBasedTrainLoop', max_epochs=max_epochs, val_interval=12)
val_cfg = dict(type='ValLoop')
test_cfg = dict(type='TestLoop')

param_scheduler = [
    dict(
        type='MultiStepLR',
        begin=0,
        end=max_epochs,
        by_epoch=True,
        milestones=[11],
        gamma=0.1),
]

# 8 GPUs x 2 samples per GPU.
auto_scale_lr = dict(base_batch_size=16)
