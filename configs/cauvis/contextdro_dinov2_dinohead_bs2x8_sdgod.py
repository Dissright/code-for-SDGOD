# ContextDRO-V0: frozen DINOv2-L + DINO detector with training-only,
# object-preserving, feature-space worst-context optimization.
_base_ = ['./dinov2_freeze_dinohead_bs2x8_sdgod.py']

# Two forward paths are used after warmup (clean and worst-context). A smaller
# physical batch keeps the first implementation within the baseline GPU budget;
# accumulation preserves its effective batch size of 16.
train_dataloader = dict(batch_size=2)

model = dict(
    type='ContextDRODINO',
    context_mode='learned',
    context_loss_weight=0.2,
    warmup_iters=1000,
    context_dro=dict(
        num_levels=4,
        channels=256,
        code_dim=16,
        num_envs=1,
        max_scale=0.05,
        max_shift=0.03,
        box_dilation=0.15),
)

optim_wrapper = dict(
    accumulative_counts=8,
    paramwise_cfg=dict(custom_keys={
        'context_environment': dict(lr_mult=1.0),
    }))

work_dir = 'work_dirs/contextdro_v0_12ep'
