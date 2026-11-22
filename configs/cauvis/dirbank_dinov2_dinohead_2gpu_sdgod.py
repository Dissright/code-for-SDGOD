# Two-GPU version of the direction-bank run. Only the sharding changes; the
# method, the budget and the bank are identical to the single-GPU config.
_base_ = ['./dirbank_dinov2_dinohead_bs2x8_sdgod.py']

# 2 GPUs x 2 images x 4 accumulation steps = the same effective batch of 16,
# so the learning rate and the schedule carry over unchanged.
optim_wrapper = dict(accumulative_counts=4)

model = dict(
    # warmup_iters counts calls to loss(), not optimiser steps. One GPU with
    # eight accumulation steps reached the end of warmup after 125 optimiser
    # steps; two GPUs with four steps need 500 calls to stop at the same point
    # in training.
    warmup_iters=500, )

# DINO builds its denoising queries and two-stage proposals conditionally, so
# some parameters sit out an iteration and the reducer waits for gradients that
# never arrive. This is a property of the detector, not of the adversarial
# branch: the crash happens during warmup, before that branch switches on.
model_wrapper_cfg = dict(
    type='MMDistributedDataParallel', find_unused_parameters=True)

work_dir = 'work_dirs/dirbank_12ep_2gpu'
