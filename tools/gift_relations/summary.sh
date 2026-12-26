#!/usr/bin/env bash
# Run from the Cauvis-main root, after the GPU extraction has completed.
set -eu
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=6 OMP_NUM_THREADS=6 PYTHONDONTWRITEBYTECODE=1
py=${PYTHON:-/home/yanjianhang/miniconda3/envs/cauvis/bin/python}
for job in check relations report visible replay rivals choice decompose matched switch ap; do
    "$py" -u "tools/gift_relations/$job.py"
done
