# Worst-case training over a measured bank of domain-shift directions.
#
# The budget and the bank size are both read off measurements rather than
# tuned. In standardised style units the real source-to-target shifts have norm
# 101 (dusk rainy) to 201 (night rainy), against a source per-image spread of
# 90, and eight greedily chosen directions already reach 95% of the span that
# all twenty-two achieve.
_base_ = ['./dinov2_freeze_dinohead_bs2x8_sdgod.py']

# Two detector passes after warmup, so the physical batch stays at two and
# accumulation preserves the effective batch size of 16.
train_dataloader = dict(batch_size=2)

model = dict(
    type='DirectionBankDRODINO',
    bank_path='work_dirs/pseudo_domain/direction_bank.npz',
    num_directions=8,
    # Below the smallest measured shift, so the adversary stays inside the
    # range the real domains occupy rather than past it.
    shift_norm=100.0,
    loss_weight=0.5,
    warmup_iters=1000,
    # The directions were measured from whole images, so the perturbation is
    # applied globally. Restricting it to context is an ablation, not the
    # default.
    context_only=False,
)

optim_wrapper = dict(accumulative_counts=8)

# EpochBasedTrainLoop evaluates unconditionally on the final epoch, and
# val_interval cannot suppress it, so the loop is removed entirely. Evaluate
# separately with tools/test.py.
val_cfg = None
val_dataloader = None
val_evaluator = None

default_hooks = dict(
    checkpoint=dict(type='CheckpointHook', interval=1, max_keep_ckpts=2))

work_dir = 'work_dirs/dirbank_12ep'
