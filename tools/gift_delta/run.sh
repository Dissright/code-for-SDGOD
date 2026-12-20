#!/usr/bin/env bash
set -euo pipefail
dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "$dir/../.."
gift="${GIFT_DIR:-$PWD/../GIFT}"
python="${GIFT_PYTHON:-$HOME/miniconda3/envs/cauvis/bin/python}"
config="$PWD/configs/cauvis/gift_delta.py"
export PYTHONPATH="$gift:$dir:$PWD/tools/gift_localization"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export CUDA_DEVICE_ORDER=PCI_BUS_ID
mode="${1:-}"
case "$mode" in
    smoke) count=1 ;;
    control|control-fixed) count=2; model=DINO ;;
    delta|delta-fixed) count=2; model=GIFTDeltaDINO ;;
    *) echo "Usage: bash $0 {smoke|control|delta|control-fixed|delta-fixed}" >&2; exit 2 ;;
esac
if [[ "$mode" == *-fixed ]]; then
    config="$PWD/configs/cauvis/gift_delta_modes.py"
fi
requested="${TRAIN_GPUS:-auto}"
if [[ "$requested" != auto && "$requested" != *,* ]]; then
    count=1
fi
visible="$("$python" tools/gift_localization/select_gpus.py "$requested" --count "$count")"
export CUDA_VISIBLE_DEVICES="$visible"
if [[ "$mode" == smoke ]]; then
    exec "$python" -u "$dir/smoke.py" "$config" "$gift/weights/gift_detr_dwd.pth"
fi
batch="${DELTA_BATCH:-1}"
if [[ "$batch" != 1 && ! ( "$batch" == 2 && "$count" == 1 ) ]]; then
    echo 'Use DELTA_BATCH=1 or select a single GPU for DELTA_BATCH=2.' >&2
    exit 2
fi
if [[ "$count" == 1 ]]; then
    runner=("$python" -u)
    launcher=none
    accum=$((2 / batch))
    name="${mode}_1gpu_acc${accum}_bs2_12ep"
else
    runner=("$python" -m torch.distributed.run --standalone --nproc_per_node=2)
    launcher=pytorch
    accum=1
    name="${mode}_bs2_12ep"
fi
work="${DELTA_WORK_ROOT:-$PWD/work_dirs/gift_delta}/$name"
test -r checkpoints/dinov2_converted_640.pth
test -s data/daytime_sunny/VOC2007/ImageSets/Main/train.txt
args=("$gift/tools/train.py" "$config" --work-dir "$work" --launcher "$launcher"
      --cfg-options "model.type=$model" "train_dataloader.batch_size=$batch"
      "optim_wrapper.accumulative_counts=$accum")
if [[ "${DELTA_RESUME:-0}" == 1 ]]; then
    test -s "$work/last_checkpoint"
    args+=(--resume)
else
    mkdir -p "$(dirname "$work")"
    mkdir "$work"
fi
exec 9>"$work/.run.lock"
flock -n 9 || { echo "Already running in $work" >&2; exit 1; }
log="$work/launch.log"
# Detach all terminal streams and start a new session before returning to SSH.
nohup setsid bash -c '
    echo "$$" > "$1/runner.pid"
    shift
    exec "$@"
' _ "$work" "${runner[@]}" "${args[@]}" </dev/null >>"$log" 2>&1 &
pid=$!
sleep 1
if ! kill -0 "$pid" 2>/dev/null; then
    tail -n 20 "$log" >&2
    exit 1
fi
echo "Background PID $pid | GPU $visible | batch per GPU $batch | accumulation $accum"
printf 'tail -f %q\n' "$log"
