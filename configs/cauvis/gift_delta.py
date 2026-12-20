"""Two GPUs, one image per GPU, one update per step. Source-only validation."""
_base_ = './gift_sethbs.py'
custom_imports = dict(imports=['gift_localization_data', 'gift_delta'],
                      allow_failed_imports=False)
model = dict(type='GIFTDeltaDINO')
optim_wrapper = dict(accumulative_counts=1)
test_evaluator = dict(type='SDGODMetric')
