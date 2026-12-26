#!/usr/bin/env bash
# Run only on complete GPU shards. No network or optimizer is used.
set -euo pipefail
cd "$(dirname "$0")/../.."
export PYTHONPATH="$PWD/../GIFT" PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=3 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=3
export XDG_CACHE_HOME="$PWD/../tmp/gift_probe_cache" CUDA_VISIBLE_DEVICES=''
py=/home/yanjianhang/miniconda3/envs/cauvis/bin/python
for task in patch_checks patch_replay_report patch_pairs patch_targets patch_bridge; do
    "$py" -u "tools/gift_structure/$task.py"
done
