"""Same protocol as the local GIFT reproduction (mPC 59.10). Only the loss differs.

Batch 2, 12 epochs, validation only at epoch 12, so the upstream train(True) bug
never switches adapter DropPath off. run.sh selects model.type for each arm.
"""
_base_ = '../../GIFT/configs/gift/gift_dinov2_dinohead_bs1x4_dwd.py'
custom_imports = dict(imports=['gift_set_delta'], allow_failed_imports=False)
model = dict(type='GIFTSetDeltaDINO')
# Seed of the 59.10 reproduction: same detector init and image order.
randomness = dict(seed=2000864597)
