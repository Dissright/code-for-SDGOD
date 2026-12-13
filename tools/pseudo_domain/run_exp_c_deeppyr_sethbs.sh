#!/bin/bash
# Exp C: deeppyr + SET-HBS 4ep on GPU5, then test all domains. User launches this.
set -e
set -o pipefail
cd /data/yanjianhang/Cauvis-main
source ~/miniconda3/etc/profile.d/conda.sh
conda activate cauvis
export CUDA_VISIBLE_DEVICES=5
CFG=configs/cauvis/deeppyr_sethbs_dinov2_dinohead_4ep_sdgod.py
WD=work_dirs/deeppyr_sethbs_4ep
mkdir -p "$WD"
PYTHONPATH=. python tools/train.py "$CFG" --work-dir "$WD" --amp \
  2>&1 | tee "$WD/train.log"
PYTHONPATH=. python tools/test.py "$CFG" "$WD/epoch_4.pth" --work-dir "$WD/test_e4" \
  2>&1 | tee "$WD/test_e4.log"
