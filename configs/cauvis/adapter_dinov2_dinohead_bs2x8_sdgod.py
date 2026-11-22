# Control experiment: adaptable DINOv2-L backbone, no robustness objective.
#
# Identical to the frozen baseline except that ~4.8M bottleneck adapters are
# inserted after each ViT block. Any robustness objective added later must be
# credited against this run, not against the fully frozen baseline, otherwise
# the adapter's contribution and the objective's contribution cannot be told
# apart.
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
    batch_size=2,
    dataset=dict(
        filter_cfg=dict(filter_empty_gt=False), pipeline=train_pipeline))

model = dict(
    type='DINO',
    num_queries=900,
    # with_cp trades ~30% speed for a much lower peak: without it a single
    # 2-image batch peaks at 20.6GiB, which leaves no headroom on a 24GB card
    # because xFormers is unavailable here and the fallback attention keeps
    # the full attention matrix of all 24 blocks.
    backbone=dict(type='AdapterDINOv2', bottleneck=96, with_cp=True),
    bbox_head=dict(num_classes=7),
)

optim_wrapper = dict(
    type='OptimWrapper',
    optimizer=dict(type='AdamW', lr=0.0001, weight_decay=0.0001),
    clip_grad=dict(max_norm=0.1, norm_type=2),
    # One 2-image batch x 8 accumulation steps = effective batch size 16, the
    # same as the frozen baseline and the ContextDRO runs.
    accumulative_counts=8,
)

max_epochs = 12
train_cfg = dict(
    type='EpochBasedTrainLoop', max_epochs=max_epochs, val_interval=12)
test_cfg = dict(type='TestLoop')

# No validation during or after training. EpochBasedTrainLoop evaluates
# unconditionally on the final epoch ("or self._epoch == self._max_epochs"),
# so val_interval cannot suppress it; the loop is skipped only when the runner
# has no val_loop at all. Evaluate separately with tools/test.py, which uses
# test_dataloader and is unaffected.
val_cfg = None
val_dataloader = None
val_evaluator = None

param_scheduler = [
    dict(
        type='MultiStepLR',
        begin=0,
        end=max_epochs,
        by_epoch=True,
        milestones=[11],
        gamma=0.1)
]

# Keep the two most recent epochs so a 4-epoch probe can be tested and a
# longer run can be resumed after an interruption.
default_hooks = dict(
    checkpoint=dict(type='CheckpointHook', interval=1, max_keep_ckpts=2))

auto_scale_lr = dict(base_batch_size=16)

work_dir = 'work_dirs/adapter_control'
