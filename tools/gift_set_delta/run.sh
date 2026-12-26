#!/usr/bin/env bash
# Usage: bash tools/gift_set_delta/run.sh {setdelta|aug|set|delta|control|smoke}
# Trains 12 epochs in the background. Epoch 12 evaluates all five domains.
# Launch from the GIFT tree so its mmdet is imported, matching the local
# GIFT reproduction: one GPU, distributed launch, --amp, seed 2000864597.
# SEED=<int> overrides the seed. TRAIN_GPU=<index> selects the GPU.
# GIFT_PYTHON=<path> selects the interpreter. GIFT_WEIGHTS=<path> is used by smoke.
set -euo pipefail
dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
root="$(cd -- "$dir/../.." && pwd)"
python="${GIFT_PYTHON:-python}"
seed="${SEED:-2000864597}"
gpu="${TRAIN_GPU:-0}"
port="${PORT:-29517}"
config="$root/configs/cauvis/gift_set_delta.py"
weights="${GIFT_WEIGHTS:-$root/GIFT/work_dir/gift_detr_dwd/epoch_12.pth}"
export PYTHONPATH="$root/GIFT:$dir:$root/tools/gift_delta:$root/tools/gift_sethbs:$root/mmdet/models/layers"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES="$gpu"
cd "$root/GIFT"

arm="${1:-}"
case "$arm" in
    smoke) exec "$python" -u "$dir/smoke.py" "$config" "$weights" ;;
    setdelta) model=GIFTSetDeltaDINO ;;
    aug) model=GIFTAugDINO ;;
    set) model=GIFTWithSETHBS ;;
    delta) model=GIFTDeltaDINO ;;
    control) model=DINO ;;
    *) sed -n '2,7p' "$0" >&2; exit 2 ;;
esac

test -r "$root/checkpoints/dinov2_converted_640.pth"
data_root="$(awk -F"'" '/^data_root/{print $2; exit}' "$root/GIFT/configs/_base_/datasets/Sdgod.py")"
test -d "${data_root}Daytime_Sunny/daytime_clear/VOC2007/JPEGImages"

work="$root/work_dirs/gift_set_delta/${arm}_seed${seed}"
mkdir -p "$(dirname "$work")"
mkdir "$work"  # Refuse to overwrite an existing run.
log="$work/train.log"
nohup setsid bash -c '
    log=$1; shift
    "$@" >>"$log" 2>&1
' _ "$log" "$python" -m torch.distributed.launch --nproc_per_node=1 --master_port="$port" \
    "$root/GIFT/tools/train.py" "$config" --launcher pytorch --amp --work-dir "$work" \
    --cfg-options "model.type=$model" "randomness.seed=$seed" \
    "model.backbone.init_cfg.checkpoint=$root/checkpoints/dinov2_converted_640.pth" \
    </dev/null >/dev/null 2>&1 &
echo "Started $arm (seed $seed, GPU $gpu)"
printf 'tail -f %q\n' "$log"
