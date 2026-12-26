set -eu
export CUDA_VISIBLE_DEVICES=GPU-152452c7-2120-84fb-82ad-cb88ec70cbc0
export PYTHONPATH="$PWD/../GIFT" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
nvidia-smi -i "$CUDA_VISIBLE_DEVICES" --query-gpu=memory.used,utilization.gpu --format=csv,noheader,nounits | awk -F, '$1>=200||$2!=0{exit 1} END{if(!NR)exit 1}'
exec ~/miniconda3/envs/cauvis/bin/python -u work_dirs/qk_check/intervene.py >work_dirs/qk_check/inference.log 2>&1
