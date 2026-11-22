_base_ = ['./dirbank_random_dinov2_dinohead_2gpu_sdgod.py']
# 3 GPUs x 2 images x 3 accumulation = 18; 16 is not reachable with 3 GPUs.
optim_wrapper = dict(accumulative_counts=3)
model = dict(warmup_iters=375, )
work_dir = 'work_dirs/dirbank_random_12ep_3gpu'
