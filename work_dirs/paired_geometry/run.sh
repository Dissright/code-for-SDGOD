#!/bin/bash
set -eu
root=/data/yanjianhang/Cauvis-main
export PYTHONDONTWRITEBYTECODE=1 TMPDIR=/data/yanjianhang/tmp/gift_probe_cache
export MPLCONFIGDIR="$TMPDIR/matplotlib" XDG_CACHE_HOME="$TMPDIR" CUDA_CACHE_PATH="$TMPDIR/cuda"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
case "$1" in
    base) export PYTHONPATH="$root" ;;
    gift) export PYTHONPATH=/data/yanjianhang/GIFT ;;
    *) exit 2 ;;
esac
exec /home/yanjianhang/miniconda3/envs/cauvis/bin/python -u "$root/work_dirs/paired_geometry/extract.py" "$1"
