# Full SDGOD evaluation configuration for context-only robustness diagnostics.
# It changes neither training settings nor the detector architecture.
_base_ = ['./dinov2_freeze_dinohead_bs2x8_sdgod.py']

# These strings match the directories in Sdgod_flat.py.  The custom metric
# uses them to report one mAP per domain instead of pooling four as "unknown".
test_evaluator = dict(
    type='SDGODMetric',
    dataset_keys=[
        'daytime_sunny', 'daytime_foggy', 'dusk_rainy', 'night_rainy',
        'Night-Sunny'
    ],
    mean_used_keys=[
        'daytime_foggy', 'dusk_rainy', 'night_rainy', 'Night-Sunny'
    ],
    eval_mode='11points',
    metric=['mAP'])
