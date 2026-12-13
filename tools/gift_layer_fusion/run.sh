#!/usr/bin/env bash
set -euo pipefail

DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd -- "$DIR/../.." && pwd)"
GIFT_DIR="${GIFT_DIR:-$(dirname "$ROOT")/GIFT}"
PYTHON_BIN="${GIFT_PYTHON:-$HOME/miniconda3/envs/cauvis/bin/python}"
WORK_ROOT="${FUSION_WORK_ROOT:-$ROOT/work_dirs/gift_layer_fusion}"
CACHE_DIR="${FUSION_CACHE_DIR:-$(dirname "$ROOT")/tmp/gift_layer_fusion}"
CONFIG="$ROOT/configs/cauvis/gift_layer_fusion.py"
SELECTOR="$ROOT/tools/gift_localization/select_gpus.py"
WEIGHTS="$GIFT_DIR/weights/gift_detr_dwd.pth"

cd "$ROOT"
mkdir -p "$CACHE_DIR"/{matplotlib,cuda} "$WORK_ROOT"
export PYTHONPATH="$GIFT_DIR:$DIR:$ROOT/tools/gift_localization"
export TMPDIR="$CACHE_DIR" XDG_CACHE_HOME="$CACHE_DIR" MPLCONFIGDIR="$CACHE_DIR/matplotlib"
export CUDA_CACHE_PATH="$CACHE_DIR/cuda" PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export CUDA_DEVICE_ORDER=PCI_BUS_ID

action="${1:-}"
variant="${2:-gated}"
case "$action" in
    suite|pilot|source|target|smoke|check) ;;
    *) echo "Usage: $0 {suite|pilot MODE|source MODE|target MODE|smoke|check}" >&2; exit 2 ;;
esac
case "$variant" in
    self|add|gated) ;;
    baseline) if [[ "$action" != source && "$action" != target ]]; then exit 2; fi ;;
    *) echo 'MODE must be self, add or gated.' >&2; exit 2 ;;
esac

visible="$("$PYTHON_BIN" "$SELECTOR" "${TRAIN_GPUS:-${CUDA_VISIBLE_DEVICES:-auto}}")"
if [[ "$action" == smoke || "$action" == check ]]; then
    export CUDA_VISIBLE_DEVICES="${visible%%,*}"
    if [[ "$action" == smoke ]]; then exec "$PYTHON_BIN" "$DIR/smoke.py"; fi
    work="$WORK_ROOT/runner_check"
    mkdir -p "$work"
    exec "$PYTHON_BIN" "$GIFT_DIR/tools/train.py" "$DIR/runner_check.py" --work-dir "$work" \
        --cfg-options "load_from=$WEIGHTS"
fi
export CUDA_VISIBLE_DEVICES="$visible"
IFS=, read -r -a gpus <<< "$visible"
ranks=${#gpus[@]}
batch=1
accum=$(( (16 + ranks / 2) / ranks ))
echo "GPUs $visible | ranks $ranks | per-GPU batch $batch | effective batch $((ranks * batch * accum))"

launch() {
    if (( ranks > 1 )); then
        "$PYTHON_BIN" -m torch.distributed.run --standalone --nproc_per_node "$ranks" "$@" --launcher pytorch
    else
        "$PYTHON_BIN" "$@"
    fi
}

pilot() {
    local mode="$1"
    local dest="$WORK_ROOT/$mode"
    local size="${FUSION_PILOT_IMAGES:-2048}"
    local manifest="$ROOT/data/daytime_sunny/VOC2007/ImageSets/Main/train.txt"
    local split="$WORK_ROOT/source_train_$size.txt"
    "$PYTHON_BIN" "$DIR/subset.py" "$manifest" "$split" "$size"
    test ! -e "$dest/last_checkpoint" || {
        echo "$dest already has a checkpoint. Use a different FUSION_WORK_ROOT." >&2
        exit 2
    }
    mkdir -p "$dest"
    "$PYTHON_BIN" "$SELECTOR" "$visible" >/dev/null
    launch "$GIFT_DIR/tools/train.py" "$CONFIG" --work-dir "$dest" --cfg-options \
        "load_from=$WEIGHTS" "model.backbone.fusion_mode=$mode" \
        "train_dataloader.dataset.ann_file=$split" "train_dataloader.batch_size=$batch" \
        "optim_wrapper.accumulative_counts=$accum" 2>&1 | tee -a "$dest/console.log"
}

case "$action" in
    pilot) pilot "$variant" ;;
    suite) for mode in self add gated; do pilot "$mode"; done ;;
    source|target)
        mode="$variant"
        checkpoint="$WORK_ROOT/$mode/epoch_1.pth"
        if [[ "$mode" == baseline ]]; then checkpoint="$WEIGHTS"; mode=gated; fi
        test -r "$checkpoint"
        if [[ "$action" == source ]]; then
            CONFIG="$ROOT/configs/cauvis/gift_layer_fusion_source.py"
        fi
        dest="$WORK_ROOT/$variant/${action}_test"
        mkdir -p "$dest"
        launch "$GIFT_DIR/tools/test.py" "$CONFIG" "$checkpoint" --work-dir "$dest" \
            --cfg-options "model.backbone.fusion_mode=$mode" 2>&1 | tee -a "$dest/console.log"
        ;;
esac
