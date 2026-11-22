# ContextDRO-V2: amortized worst-context generator on a frozen DINOv2-L.
#
# V1 enumerated `num_envs` environments and took the max, so its cost grew
# linearly while its worst case stayed within +-0.5% of the clean risk. V2
# drops the enumeration entirely: one conditional generator emits a single
# perturbation per image, so the cost is fixed at one extra detector pass.
_base_ = ['./dinov2_freeze_dinohead_bs2x8_sdgod.py']

# Two forward paths after warmup, so the physical batch stays small and
# accumulation preserves the effective batch size of 16.
train_dataloader = dict(batch_size=2)

model = dict(
    type='ContextDROv2DINO',
    context_loss_weight=0.2,
    warmup_iters=1000,
    context_generator=dict(
        num_levels=4,
        channels=256,
        # Spatial structure is the point: per-channel statistics alone do not
        # separate the hard target domains from the easy ones, so the
        # perturbation is built from low-resolution modulation maps.
        num_modes=4,
        spatial_size=8,
        code_dim=32,
        hidden_dim=128,
        # V1 allowed a gain of 0.05 and an offset of 0.03. The measured
        # source-to-target shift in the context region is a gain of 0.06-0.11
        # and an offset of 0.19-0.35 in units of the source std, so V1's gain
        # was about right while its offset sat an order of magnitude below the
        # phenomenon it was meant to model. The gain is therefore nudged into
        # the measured band and the offset is corrected but deliberately left
        # under it: a worst case chosen inside a ball is harder than the one
        # coherent direction reality picks at the same radius.
        max_scale=0.08,
        max_shift=0.12,
        # Start at half the budget and let the adversary earn the rest, so a
        # slightly generous ceiling costs nothing unless the gates reach 1.0.
        init_strength=0.5,
        box_dilation=0.15),
)

optim_wrapper = dict(
    accumulative_counts=8,
    paramwise_cfg=dict(
        custom_keys={'context_generator': dict(lr_mult=1.0)}))

# No validation during or after training. EpochBasedTrainLoop evaluates
# unconditionally on the final epoch ("or self._epoch == self._max_epochs"),
# so val_interval cannot suppress it; the loop is skipped only when the runner
# has no val_loop at all. Evaluate separately with tools/test.py, which uses
# test_dataloader and is unaffected.
val_cfg = None
val_dataloader = None
val_evaluator = None

# The shared default saves only at epoch 12, which is useless for a 4-epoch
# probe. Keep every epoch and retain the two most recent.
default_hooks = dict(
    checkpoint=dict(type='CheckpointHook', interval=1, max_keep_ckpts=2))

work_dir = 'work_dirs/contextdro_v2_4ep'
