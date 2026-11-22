"""Four-epoch learned-adversary arm of the ContextDRO V0 controls."""

_base_ = ['./contextdro_control_double_clean_4ep_sdgod.py']

model = dict(context_mode='learned')
work_dir = 'work_dirs/contextdro_control_learned_4ep'
