#!/usr/bin/env bash
# Run from any directory. GPU selection is checked immediately before launch.
set -euo pipefail

DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd -- "$DIR/../.." && pwd)"
GIFT_DIR="${GIFT_DIR:-$(dirname "$ROOT")/GIFT}"
PYTHON_BIN="${GIFT_PYTHON:-$HOME/miniconda3/envs/cauvis/bin/python}"
WORK_ROOT="${GIFT_WORK_ROOT:-$ROOT/work_dirs/gift_localization}"
CACHE_DIR="${GIFT_CACHE_DIR:-$(dirname "$ROOT")/tmp/gift_localization}"
CONFIG="$ROOT/configs/cauvis/gift_localization_12ep.py"

cd "$ROOT"
mkdir -p "$CACHE_DIR"/{matplotlib,cuda} "$WORK_ROOT"
export TMPDIR="$CACHE_DIR" MPLCONFIGDIR="$CACHE_DIR/matplotlib" CUDA_CACHE_PATH="$CACHE_DIR/cuda"
export XDG_CACHE_HOME="$CACHE_DIR" PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONPATH="$GIFT_DIR:$DIR"
export CUDA_DEVICE_ORDER=PCI_BUS_ID

action="${1:-}"
case "$action" in
    suite|off|global|local|resume|test|smoke) ;;
    *) echo "Usage: $0 {suite|off|global|local|resume VARIANT|test VARIANT|smoke}" >&2; exit 2 ;;
esac
if [[ "$action" == resume || "$action" == test ]]; then
    case "${2:-}" in off|global|local) ;; *) echo "Specify off, global or local." >&2; exit 2 ;; esac
fi
if [[ "$action" != test ]]; then
    test -r "$GIFT_DIR/weights/gift_detr_dwd.pth"
    test -r "$ROOT/data/daytime_sunny/VOC2007/ImageSets/Main/train.txt"
    if [[ "$action" != smoke ]]; then
        for view in clean jpeg color_cast; do
            test -r "$ROOT/work_dirs/pseudo_val/$view/VOC2007/ImageSets/Main/val.txt"
        done
    fi
fi

requested="${TRAIN_GPUS:-${CUDA_VISIBLE_DEVICES:-auto}}"
visible="$("$PYTHON_BIN" "$DIR/select_gpus.py" "$requested")"
export CUDA_VISIBLE_DEVICES="$visible"
IFS=, read -r -a gpu_list <<< "$visible"
ranks=${#gpu_list[@]}
batch="${GIFT_BATCH_PER_GPU:-1}"
if [[ ! "$batch" =~ ^[1-9][0-9]*$ ]]; then
    echo "GIFT_BATCH_PER_GPU must be a positive integer." >&2
    exit 2
fi
accum=$(( (16 + ranks * batch / 2) / (ranks * batch) ))
if (( accum < 1 )); then accum=1; fi
echo "GPU UUIDs $CUDA_VISIBLE_DEVICES | ranks $ranks | per-GPU batch $batch | accumulation $accum | effective batch $((ranks * batch * accum))"

launch() {
    if (( ranks > 1 )); then
        "$PYTHON_BIN" -m torch.distributed.run --standalone --nproc_per_node "$ranks" "$@" --launcher pytorch
    else
        "$PYTHON_BIN" "$@"
    fi
}
train() {
    local variant="$1"
    shift
    local dest="$WORK_ROOT/$variant"
    mkdir -p "$dest"
    local layout="$dest/batch_layout"
    local new_layout="$ranks $batch $accum"
    if (( $# == 0 )) && [[ -e "$dest/last_checkpoint" ]]; then
        echo "$dest already has a checkpoint. Use resume $variant or set a new GIFT_WORK_ROOT." >&2
        exit 2
    fi
    if (( $# > 0 )) && [[ ! -s "$dest/last_checkpoint" ]]; then
        echo "No checkpoint to resume in $dest." >&2
        exit 2
    fi
    if (( $# > 0 )) && { [[ ! -s "$layout" ]] || [[ "$(cat "$layout")" != "$new_layout" ]]; }; then
        echo "Resume uses the original rank count, per-GPU batch, and accumulation in $layout." >&2
        exit 2
    fi
    echo "$new_layout" > "$layout"
    "$PYTHON_BIN" "$DIR/select_gpus.py" "$CUDA_VISIBLE_DEVICES" >/dev/null
    launch "$GIFT_DIR/tools/train.py" "$CONFIG" --work-dir "$dest" --find_unused_parameters "$@" \
        --cfg-options "load_from=$GIFT_DIR/weights/gift_detr_dwd.pth" "model.consistency=$variant" \
        "train_dataloader.batch_size=$batch" "optim_wrapper.accumulative_counts=$accum" \
        2>&1 | tee -a "$dest/console.log"
}

case "$action" in
    suite) for variant in off global local; do train "$variant"; done ;;
    off|global|local) train "$action" ;;
    resume) train "$2" --resume ;;
    test)
        variant="$2"
        checkpoint="$WORK_ROOT/$variant/epoch_12.pth"
        test -r "$checkpoint"
        launch "$GIFT_DIR/tools/test.py" "$CONFIG" "$checkpoint" --work-dir "$WORK_ROOT/$variant/target_test" \
            2>&1 | tee -a "$WORK_ROOT/$variant/target_test.log"
        ;;
    smoke)
        variant="${2:-local}"
        launch "$GIFT_DIR/tools/train.py" "$DIR/smoke_config.py" --work-dir "$WORK_ROOT/smoke_$variant" --find_unused_parameters \
            --cfg-options "load_from=$GIFT_DIR/weights/gift_detr_dwd.pth" "model.consistency=$variant" \
            "train_dataloader.batch_size=$batch"
        ;;
esac
