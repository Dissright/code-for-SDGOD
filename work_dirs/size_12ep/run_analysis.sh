#!/bin/bash
cd /data/yanjianhang/Cauvis-main
source ~/miniconda3/etc/profile.d/conda.sh
conda activate cauvis
export PYTHONPATH=. TMPDIR=/data/yanjianhang/tmp
OUT=work_dirs/size_12ep
python tools/pseudo_domain/size_ap.py --fine $OUT/base_clean.pkl $OUT/base_fdn.pkl $OUT/base_ns.pkl > $OUT/size_ap_fine_base.txt 2>&1
for m in deeppyr sethbs; do
  ( python tools/pseudo_domain/bootstrap_ap.py --a $OUT/base_fdn.pkl $OUT/base_ns.pkl --b $OUT/${m}_fdn.pkl $OUT/${m}_ns.pkl \
      --a-name base12ep --b-name $m --iters 1000 --out $OUT/boot_${m}.npz > $OUT/boot_${m}.txt 2>&1
    python tools/pseudo_domain/bootstrap_ap.py --a $OUT/base_clean.pkl --b $OUT/${m}_clean.pkl \
      --a-name base12ep --b-name $m --iters 1000 --out $OUT/boot_${m}_clean.npz > $OUT/boot_${m}_clean.txt 2>&1 ) &
done
wait
echo "$(date '+%F %T') analysis finished" >> $OUT/queue.log
