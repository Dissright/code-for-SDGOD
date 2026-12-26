#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
export CUDA_VISIBLE_DEVICES=GPU-1e5c0def-8c60-3f5f-3f6b-9ad47e1e5e23
export PYTHONPATH="$PWD/../GIFT" PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=3 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=3
export XDG_CACHE_HOME="$PWD/../tmp/gift_probe_cache" CUDA_CACHE_PATH="$PWD/../tmp/gift_probe_cache/cuda"
mkdir -p work_dirs/gift_structure/calibrated
exec 9>work_dirs/gift_structure/job.lock
flock -w 1200 9 || exit 1
read -r used util < <(nvidia-smi -i "$CUDA_VISIBLE_DEVICES" --query-gpu=memory.used,utilization.gpu --format=csv,noheader,nounits | tr -d ',')
echo "GPU 0 memory $used MiB utilization $util%"
if [ "$used" -ge 1100 ] || [ "$util" -gt 0 ]; then echo 'busy, skipped'; exit 2; fi
py=/home/yanjianhang/miniconda3/envs/cauvis/bin/python
"$py" -u tools/gift_structure/intervene.py --calibrated
"$py" -u tools/gift_structure/calibrate.py
echo 'Calibration checks complete'
