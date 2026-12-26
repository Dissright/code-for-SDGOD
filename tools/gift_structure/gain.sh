#!/usr/bin/env bash
# Wait for the structure job to release its lock, then check GPU availability again.
set -euo pipefail
cd "$(dirname "$0")/../.."
out=work_dirs/gift_structure
mkdir -p "$out/gain"
exec 8>"$out/gain/job.lock"
flock -n 8 || exit 1
exec 9>"$out/job.lock"
echo 'Waiting for the structure evaluation to finish'
flock -w 5400 9 || exit 2
test -s "$out/all.csv" && test -s "$out/part_0992.npz" || exit 3
export CUDA_VISIBLE_DEVICES=GPU-1e5c0def-8c60-3f5f-3f6b-9ad47e1e5e23
export PYTHONPATH="$PWD/../GIFT" PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=3 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=3
export XDG_CACHE_HOME="$PWD/../tmp/gift_probe_cache" CUDA_CACHE_PATH="$PWD/../tmp/gift_probe_cache/cuda"
read -r used util < <(nvidia-smi -i "$CUDA_VISIBLE_DEVICES" --query-gpu=memory.used,utilization.gpu --format=csv,noheader,nounits | tr -d ',')
echo "GPU 0 memory $used MiB utilization $util%"
if [ "$used" -ge 1100 ] || [ "$util" -gt 0 ]; then echo 'busy, skipped'; exit 4; fi
py=/home/yanjianhang/miniconda3/envs/cauvis/bin/python
"$py" -u tools/gift_structure/intervene.py --gain
"$py" -u tools/gift_structure/report.py --gain
echo 'Gain evaluation complete'
