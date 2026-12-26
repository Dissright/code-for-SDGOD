# Experiment Outputs

All new experiments should write to `work_dirs/<experiment_name>`.
Timestamped subdirectories, config snapshots, scalar histories, logs, and final
checkpoints are kept together so that each result remains reproducible.

## Retained experiments

| Directory | Purpose | Checkpoints | Target-domain mAP |
| --- | --- | --- | --- |
| `baseline_12ep` | Frozen-DINO baseline, full run | `epoch_12.pth` | 56.0 / 62.0 / 45.0 / 59.7 (avg 55.7) |
| `baseline_4ep` | Historical 4-epoch baseline | `epoch_4.pth` | 46.2 / 50.0 / 38.0 / 48.6 (avg 45.7) |
| `contextdro_v0` | ContextDRO V0, 4- and 12-epoch runs | `epoch_4.pth`, `epoch_12.pth` | 12 ep: 55.7 / 60.9 / 45.5 / 60.2 (avg 55.6) |
| `contextdro_v2_4ep` | ContextDRO V2 diagnostic run | `epoch_4.pth` | 46.5 / 51.0 / 37.3 / 49.6 (avg 46.1) |

The historical 4-epoch baseline and ContextDRO V0 runs used different seeds
and physical batches, so their scores are not a strict control comparison.
The strict four-arm controls use the `contextdro_control_*_4ep_sdgod.py`
configs and have not been run yet.

## Archive

`archive/` contains small historical evaluation logs and configuration
snapshots. It intentionally contains no large prediction caches or discarded
smoke-test checkpoints.
