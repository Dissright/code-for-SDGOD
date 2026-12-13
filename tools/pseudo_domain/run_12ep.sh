#!/bin/bash
# Usage: run_12ep.sh <deeppyr|sethbs> <gpu>
# Train 12 epochs on one GPU, then test every domain. User launches this.
set -e
set -o pipefail
NAME=$1
GPU=$2
cd /data/yanjianhang/Cauvis-main
source ~/miniconda3/etc/profile.d/conda.sh
conda activate cauvis
export CUDA_VISIBLE_DEVICES=$GPU
CFG=configs/cauvis/${NAME}_dinov2_dinohead_12ep_sdgod.py
WD=work_dirs/${NAME}_12ep
mkdir -p "$WD"
PYTHONPATH=. python tools/train.py "$CFG" --work-dir "$WD" --amp \
  2>&1 | tee "$WD/train.log"
PYTHONPATH=. python tools/test.py "$CFG" "$WD/epoch_12.pth" --work-dir "$WD/test_e12" \
  2>&1 | tee "$WD/test_e12.log"
