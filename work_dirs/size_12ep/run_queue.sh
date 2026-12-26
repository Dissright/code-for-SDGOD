#!/bin/bash
# Dump per-image predictions for baseline_4ep / deeppyr_4ep / sethbs_4ep on idle
# GPUs as they free up, then size-binned AP and paired bootstrap on CPU.
cd /data/yanjianhang/Cauvis-main
source ~/miniconda3/etc/profile.d/conda.sh
conda activate cauvis
export PYTHONPATH=.
export TMPDIR=/data/yanjianhang/tmp
OUT=work_dirs/size_12ep
LOG=$OUT/queue.log
mkdir -p $OUT

declare -A CFG CKPT
CFG[base]=work_dirs/baseline_12ep/dinov2_freeze_dinohead_bs2x8_sdgod.py
CKPT[base]=work_dirs/baseline_12ep/epoch_12.pth
CFG[deeppyr]=configs/cauvis/deeppyr_dinov2_dinohead_12ep_sdgod.py
CKPT[deeppyr]=work_dirs/deeppyr_12ep/epoch_12.pth
CFG[sethbs]=configs/cauvis/sethbs_dinov2_dinohead_12ep_sdgod.py
CKPT[sethbs]=work_dirs/sethbs_12ep/epoch_12.pth

JOBS=()
for m in base deeppyr sethbs; do
  JOBS+=("$m|ns|--domains Night-Sunny")
  JOBS+=("$m|fdn|--domains daytime_foggy dusk_rainy night_rainy")
  JOBS+=("$m|clean|--data-root work_dirs/pseudo_val --domains clean")
done

declare -A BUSY   # gpu -> pid
free_gpu() {
  nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits |
  while IFS=', ' read -r idx mem; do
    if [ "$mem" -lt 1500 ] && [ -z "${BUSY[$idx]}" ]; then echo "$idx"; break; fi
  done
}

i=0
while [ $i -lt ${#JOBS[@]} ] || [ ${#BUSY[@]} -gt 0 ]; do
  for g in "${!BUSY[@]}"; do
    if ! kill -0 "${BUSY[$g]}" 2>/dev/null; then
      echo "$(date '+%F %T') gpu$g done pid=${BUSY[$g]}" >> $LOG
      unset "BUSY[$g]"
    fi
  done
  if [ $i -lt ${#JOBS[@]} ]; then
    g=$(free_gpu)
    if [ -n "$g" ]; then
      job="${JOBS[$i]}"; m="${job%%|*}"; rest="${job#*|}"; tag="${rest%%|*}"; args="${rest#*|}"
      pkl=$OUT/${m}_${tag}.pkl
      if [ -s "$pkl" ]; then
        echo "$(date '+%F %T') skip existing $pkl" >> $LOG
      else
        CUDA_VISIBLE_DEVICES=$g python -u tools/pseudo_domain/dump_preds.py \
          ${CFG[$m]} ${CKPT[$m]} $args --out $pkl \
          > $OUT/${m}_${tag}.log 2>&1 &
        BUSY[$g]=$!
        echo "$(date '+%F %T') launch ${m}_${tag} on gpu$g pid=$!" >> $LOG
        sleep 45   # let it allocate before the next free-GPU check
      fi
      i=$((i + 1))
      continue
    fi
  fi
  sleep 60
done

echo "$(date '+%F %T') all dumps finished, analysis" >> $LOG
for m in base deeppyr sethbs; do
  python tools/pseudo_domain/size_ap.py --fine \
    $OUT/${m}_clean.pkl $OUT/${m}_fdn.pkl $OUT/${m}_ns.pkl \
    > $OUT/size_ap_fine_${m}.txt 2>&1
done
for m in deeppyr sethbs; do
  python tools/pseudo_domain/bootstrap_ap.py \
    --a $OUT/base_fdn.pkl $OUT/base_ns.pkl \
    --b $OUT/${m}_fdn.pkl $OUT/${m}_ns.pkl \
    --a-name base12ep --b-name $m --iters 1000 \
    --out $OUT/boot_${m}.npz > $OUT/boot_${m}.txt 2>&1
  python tools/pseudo_domain/bootstrap_ap.py \
    --a $OUT/base_clean.pkl --b $OUT/${m}_clean.pkl \
    --a-name base12ep --b-name $m --iters 1000 \
    --out $OUT/boot_${m}_clean.npz > $OUT/boot_${m}_clean.txt 2>&1
done
echo "$(date '+%F %T') analysis finished" >> $LOG
