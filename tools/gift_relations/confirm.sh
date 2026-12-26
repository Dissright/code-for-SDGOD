#!/usr/bin/env bash
# Run from the project root. Only frozen source inference, no optimizer.
set -eu
export CUDA_VISIBLE_DEVICES=GPU-1e5c0def-8c60-3f5f-3f6b-9ad47e1e5e23
export PYTHONPATH="$PWD/../GIFT:$PWD/tools/gift_delta:$PWD/tools/gift_localization"
export OMP_NUM_THREADS=6 MKL_NUM_THREADS=6 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
py=/home/yanjianhang/miniconda3/envs/cauvis/bin/python
cache=/dev/shm/gift_relations_yanjianhang_128_996
umask 077
mkdir -p "$cache"
exec 9>"$cache/run.lock"
flock -n 9 || exit 1
used=$(nvidia-smi -i "$CUDA_VISIBLE_DEVICES" --query-gpu=memory.used --format=csv,noheader,nounits)
echo "GPU 0 memory before inference $used MiB"
if [ "$used" -ge 1100 ]; then echo 'GPU busy, skipped'; exit 2; fi
"$py" -u tools/gift_relations/cross.py --start 128 --end 996 --cache "$cache"
echo 'inference complete'
"$py" -u tools/gift_relations/cross_report.py --start 128 --end 996 --cache "$cache"
echo 'report complete'
