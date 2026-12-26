#!/usr/bin/env bash
# Waits for an idle GPU, then runs the 960-px test-time resolution check and
# the size-binned AP on its outputs.
cd /data/yanjianhang/Cauvis-main
source ~/miniconda3/etc/profile.d/conda.sh && conda activate cauvis
O=work_dirs/res_test
B="configs/cauvis/dinov2_freeze_dinohead_bs2x8_sdgod.py work_dirs/baseline_12ep/epoch_12.pth"
P="python tools/pseudo_domain/dump_preds.py"

while true; do
  GPU=$(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits \
        | awk -F', ' '$2 < 1500 {print $1; exit}')
  [ -n "$GPU" ] && break
  sleep 120
done
echo "$(date) using GPU $GPU" > $O/queue.log

export CUDA_VISIBLE_DEVICES=$GPU PYTHONPATH=.
$P $B --data-root work_dirs/pseudo_val --domains clean --scale 960 \
   --batch-size 2 --out $O/base960_clean.pkl > $O/base960_clean.log 2>&1
$P $B --domains night_rainy --scale 960 --batch-size 2 \
   --out $O/base960_night_rainy.pkl > $O/base960_night_rainy.log 2>&1
$P $B --domains daytime_foggy --scale 960 --batch-size 2 \
   --out $O/base960_foggy.pkl > $O/base960_foggy.log 2>&1

CUDA_VISIBLE_DEVICES="" python tools/pseudo_domain/size_ap.py \
   $O/base960_clean.pkl $O/base960_night_rainy.pkl $O/base960_foggy.pkl \
   --fine > $O/size_ap_fine_960.txt 2>&1
echo "$(date) done" >> $O/queue.log
