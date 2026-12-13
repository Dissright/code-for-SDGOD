"""deeppyr + SET-HBS: every pyramid level from blocks 20-23, plus the HBS
auxiliary loss. Size-binned AP showed deeppyr gains on 64-192 px objects and
SET-HBS on 32-64 px objects at a cost on >192 px ones; this tests whether the
two add up. Training recipe identical to sethbs_dinov2_dinohead_4ep_sdgod.py.
"""
_base_ = ['./sethbs_dinov2_dinohead_4ep_sdgod.py']

model = dict(backbone=dict(out_indices=[20, 21, 22, 23]))

work_dir = 'work_dirs/deeppyr_sethbs_4ep'
