#!/bin/bash
# Exp A2: second deeppyr 4ep run (different seed) on GPU6 to measure run-to-run
# variance; bootstrap only covers test-set sampling. User launches this.
set -e
set -o pipefail
cd /data/yanjianhang/Cauvis-main
source ~/miniconda3/etc/profile.d/conda.sh
conda activate cauvis
export CUDA_VISIBLE_DEVICES=6
CFG=configs/cauvis/deeppyr_dinov2_dinohead_4ep_sdgod.py
WD=work_dirs/deeppyr_4ep_run2
mkdir -p "$WD"
PYTHONPATH=. python tools/train.py "$CFG" --work-dir "$WD" --amp \
  --cfg-options randomness.seed=1 \
  2>&1 | tee "$WD/train.log"
PYTHONPATH=. python tools/test.py "$CFG" "$WD/epoch_4.pth" --work-dir "$WD/test_e4" \
  2>&1 | tee "$WD/test_e4.log"
