#!/usr/bin/env bash
# CPU reports only. If started while inference is live, poll its atomically published files.
set -euo pipefail
cd "$(dirname "$0")/../.."
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
py=${PYTHON:-$HOME/miniconda3/envs/cauvis/bin/python}
out=work_dirs/gift_contrast
wait_file() {
    local file=$1 log=$2
    until [[ -s "$file" ]]; do
        if grep -qs 'Traceback (most recent call last)' "$log" || (( SECONDS > 14400 )); then
            echo "Missing $file. Check $log" >&2
            exit 1
        fi
        sleep 15
    done
}
wait_file "$out/img_0995.npz" "$out/gpu.log"
"$py" -u tools/gift_contrast/report.py
wait_file "$out/ablate_0864.npz" "$out/ablate.log"
"$py" -u tools/gift_contrast/detection.py
