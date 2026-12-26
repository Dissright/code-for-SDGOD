#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=3 MKL_NUM_THREADS=3 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
out=work_dirs/gift_contrast/controls
echo "CPU report watcher started, PID $$"
trap 'echo "CPU report watcher exited with status $?"' EXIT
for n in 1 2 3; do
    echo "Waiting for seed $((4130+n))"
    until [[ -s "$out/seed$((4130+n))_0864.npz" ]]; do
        if grep -qs 'Traceback (most recent call last)' "$out/run.log" || (( SECONDS > 14400 )); then
            echo 'Check controls/run.log' >&2
            exit 1
        fi
        sleep 15
    done
    if [[ ! -s "$out/compare_868_${n}.md" ]]; then
        "$HOME/miniconda3/envs/cauvis/bin/python" -u tools/gift_contrast/control_report.py --seeds "$n"
    fi
done
