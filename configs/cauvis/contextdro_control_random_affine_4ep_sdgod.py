"""Four-epoch random-affine control with the same V0 perturbation budget."""

_base_ = ['./contextdro_control_double_clean_4ep_sdgod.py']

model = dict(context_mode='random')
work_dir = 'work_dirs/contextdro_control_random_affine_4ep'
