#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
export PYTHONPATH="$PWD/../GIFT" PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=3 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=3
export XDG_CACHE_HOME="$PWD/../tmp/gift_probe_cache" CUDA_CACHE_PATH="$PWD/../tmp/gift_probe_cache/cuda"
out=work_dirs/gift_structure/fixed_query
mkdir -p "$out"
exec 9>"$out/manager.lock"
flock -n 9 || exit 1
py=/home/yanjianhang/miniconda3/envs/cauvis/bin/python
pids=()
while read -r index uuid used util; do
    if (( used >= 1100 || util > 0 )); then continue; fi
    if [[ -n $(nvidia-smi -i "$uuid" --query-compute-apps=pid --format=csv,noheader) ]]; then continue; fi
    read -r used util < <(nvidia-smi -i "$uuid" --query-gpu=memory.used,utilization.gpu --format=csv,noheader,nounits | tr -d ',')
    if (( used >= 1100 || util > 0 )); then continue; fi
    echo "starting GPU $index $uuid ($used MiB $util%)"
    CUDA_VISIBLE_DEVICES="$uuid" "$py" -u tools/gift_structure/fixed_query.py </dev/null >>"$out/gpu_$index.log" 2>&1 &
    pids+=("$!")
done < <(nvidia-smi --query-gpu=index,uuid,memory.used,utilization.gpu --format=csv,noheader,nounits | tr -d ',')
if (( ${#pids[@]} == 0 )); then echo 'no idle cards'; exit 2; fi
for pid in "${pids[@]}"; do wait "$pid" || echo "worker $pid exited with error"; done
CUDA_VISIBLE_DEVICES='' "$py" -u tools/gift_structure/fixed_report.py
echo 'Fixed query checks complete'
