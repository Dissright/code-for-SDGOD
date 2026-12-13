#!/bin/bash
# Exp A: deeppyr 4ep on GPU5, then test 4 target domains. User launches this.
set -e
cd /data/yanjianhang/Cauvis-main
source ~/miniconda3/etc/profile.d/conda.sh
conda activate cauvis
export CUDA_VISIBLE_DEVICES=5
CFG=configs/cauvis/deeppyr_dinov2_dinohead_4ep_sdgod.py
WD=work_dirs/deeppyr_4ep
mkdir -p "$WD"
PYTHONPATH=. python tools/train.py "$CFG" --work-dir "$WD" --amp \
  2>&1 | tee "$WD/train.log"
CKPT="$WD/epoch_4.pth"
PYTHONPATH=. python tools/test.py "$CFG" "$CKPT" --work-dir "$WD/test_e4" \
  2>&1 | tee "$WD/test_e4.log"
