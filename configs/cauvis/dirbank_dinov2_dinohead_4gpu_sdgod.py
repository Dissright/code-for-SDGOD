# Four-GPU version of the direction-bank run. Only the sharding changes; the
# method, the budget and the bank are identical to the single-GPU config.
_base_ = ['./dirbank_dinov2_dinohead_bs2x8_sdgod.py']

# 4 GPUs x 2 images x 2 accumulation steps = the same effective batch of 16,
# so the learning rate and the schedule carry over unchanged.
optim_wrapper = dict(accumulative_counts=2)

model = dict(
    # warmup_iters counts calls to loss(), not optimiser steps. One GPU with
    # eight accumulation steps reached the end of warmup after 125 optimiser
    # steps; four GPUs with two steps need 250 calls to stop at the same point
    # in training.
    warmup_iters=250, )

work_dir = 'work_dirs/dirbank_12ep_4gpu'
