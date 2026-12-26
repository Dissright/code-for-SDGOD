set -eu
export PYTHONPATH="$PWD/../GIFT" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
exec ~/miniconda3/envs/cauvis/bin/python -u work_dirs/gift_propagation/infer.py >>work_dirs/gift_propagation/inference.log 2>&1
