#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=3 MKL_NUM_THREADS=3 OPENBLAS_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1
out=work_dirs/gift_structure
src=tools/gift_structure
py=/home/yanjianhang/miniconda3/envs/cauvis/bin/python
exec 7>"$out/summary.lock"
flock -n 7 || exit 1
g++ -O3 -fPIC -shared "$src/integral.cpp" -o "$out/integral.so"
wait_for_result() {
    local dir=$1 log=$2
    until [[ -s "$dir/all.csv" ]] && grep -q 'mean_shift' "$dir/all.csv" && [[ $(wc -l < "$dir/all.csv") -eq $3 ]]; do
        if grep -Eq 'busy, skipped|Traceback \(most recent call last\)' "$log" || (( SECONDS > 5400 )); then
            echo "Incomplete $dir/all.csv. Check $log" >&2
            exit 1
        fi
        sleep 5
    done
}
wait_for_result "$out" "$out/run.log" 55
"$py" -u "$src/integral.py" heldout all
"$py" "$src/summary.py"
wait_for_result "$out/gain" "$out/gain.log" 37
"$py" -u "$src/integral.py" gain/independent gain/all
"$py" "$src/summary.py" --gain
echo 'All sensitivity checks complete'
