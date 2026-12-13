#!/usr/bin/env bash
set -euo pipefail

dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
root="$(cd -- "$dir/../.." && pwd)"
gift="${GIFT_DIR:-$(dirname "$root")/GIFT}"
python="${GIFT_PYTHON:-$HOME/miniconda3/envs/cauvis/bin/python}"
work="${HBS_WORK_ROOT:-$root/work_dirs/gift_sethbs}"
cache="${HBS_CACHE_DIR:-$(dirname "$root")/tmp/gift_sethbs}"
config="$root/configs/cauvis/gift_sethbs.py"
weights="$gift/weights/gift_detr_dwd.pth"
selector="$root/tools/gift_localization/select_gpus.py"
action="${1:-}"
run_name=full_12ep
final_checkpoint=epoch_12.pth

case "$action" in
    queue|pair|control|hbs|smoke|test-pair) ;;
    *) echo "Usage: bash $0 {queue|pair|control|hbs|smoke|test-pair}" >&2; exit 2 ;;
esac
cd "$root"
mkdir -p "$work" "$cache"/{matplotlib,cuda}
work="$(realpath "$work")"
export PYTHONPATH="$gift:$dir:$root/tools/gift_localization:$root/mmdet/models/layers"
export TMPDIR="$cache" XDG_CACHE_HOME="$cache" MPLCONFIGDIR="$cache/matplotlib"
export CUDA_CACHE_PATH="$cache/cuda" PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export CUDA_DEVICE_ORDER=PCI_BUS_ID

default_gpus=4,5
if [[ "$action" == test-pair ]]; then default_gpus=6,7; fi
if [[ "$action" == queue ]]; then default_gpus=auto; fi
requested_gpus="${TRAIN_GPUS:-$default_gpus}"
poll_seconds="${HBS_GPU_POLL_SECONDS:-30}"
requested_accum="${HBS_ACCUM_STEPS:-}"
if [[ -n "$requested_accum" && ! "$requested_accum" =~ ^[1-9][0-9]*$ ]]; then
    echo 'HBS_ACCUM_STEPS must be a positive integer.' >&2
    exit 2
fi

configure_gpus() {
    export CUDA_VISIBLE_DEVICES="$1"
    IFS=, read -r -a gpus <<< "$CUDA_VISIBLE_DEVICES"
    ranks=${#gpus[@]}
    distributed_args=(--nnodes=1 --nproc_per_node "$ranks" --rdzv_backend=c10d
        --rdzv_endpoint=localhost:0)
}

wait_for_gpus() {
    local mode="$1" selected status
    while true; do
        if selected="$("$python" "$selector" "$requested_gpus" --count 2)"; then
            if "$python" "$selector" "$selected" --count 2 >/dev/null; then
                configure_gpus "$selected"
                return
            else
                status=$?
            fi
        else
            status=$?
        fi
        if (( status != 3 )); then return "$status"; fi
        printf '[%s] %s waiting for two idle GPUs (%s). Retrying in %s seconds.\n' \
            "$(date -Is)" "$mode" "$requested_gpus" "$poll_seconds"
        sleep "$poll_seconds"
    done
}

if [[ "$action" == queue ]]; then
    if [[ ! "$poll_seconds" =~ ^[1-9][0-9]*$ ]]; then
        echo 'HBS_GPU_POLL_SECONDS must be a positive integer.' >&2
        exit 2
    fi
else
    visible="$("$python" "$selector" "$requested_gpus")"
    configure_gpus "$visible"
fi

if [[ "$action" == smoke ]]; then
    test -r "$weights"
    CUDA_VISIBLE_DEVICES="${visible%%,*}" exec "$python" "$dir/smoke.py" "$config" "$weights"
fi

if [[ "$action" == test-pair ]]; then
    for mode in control hbs; do
        dest="$work/${mode}_${run_name}"
        test -s "$dest/last_checkpoint"
        test -r "$dest/$final_checkpoint"
    done
    for mode in control hbs; do
        dest="$work/${mode}_${run_name}"
        model_type=DINO
        if [[ "$mode" == hbs ]]; then model_type=GIFTWithSETHBS; fi
        "$python" "$selector" "$visible" >/dev/null
        args=("$gift/tools/test.py" "$config" "$dest/$final_checkpoint"
            --work-dir "$dest/target_test" --cfg-options "model.type=$model_type")
        if (( ranks > 1 )); then
            "$python" -m torch.distributed.run "${distributed_args[@]}" \
                "${args[@]}" --launcher pytorch 2>&1 | tee "$dest/target_test.log"
        else
            "$python" "${args[@]}" 2>&1 | tee "$dest/target_test.log"
        fi
    done
    exit 0
fi

test -r "$root/checkpoints/dinov2_converted_640.pth"
test -s "$root/data/daytime_sunny/VOC2007/ImageSets/Main/train.txt"
exec 9>"$work/.train.lock"
flock -n 9 || {
    echo "A training command already owns $work." >&2
    exit 1
}

train() {
    local mode="$1" model_type=DINO accum
    local dest="$work/${mode}_${run_name}"
    if [[ "$mode" == hbs ]]; then model_type=GIFTWithSETHBS; fi
    local args=("$gift/tools/train.py" "$config" --work-dir "$dest")
    if [[ "${HBS_RESUME:-0}" == 1 && -s "$dest/last_checkpoint" ]]; then
        if [[ "$(< "$dest/last_checkpoint")" == "$dest/$final_checkpoint" ]]; then
            echo "$mode | already saved $final_checkpoint"
            return
        fi
        args+=(--resume)
    elif [[ -e "$dest" ]]; then
        echo "$dest already exists. Use HBS_RESUME=1 with a checkpoint or choose a new HBS_WORK_ROOT." >&2
        return 1
    fi
    if [[ "$action" == queue ]]; then
        wait_for_gpus "$mode"
    else
        "$python" "$selector" "$visible" >/dev/null
    fi
    if [[ -n "$requested_accum" ]]; then
        accum="$requested_accum"
    elif (( 16 % ranks != 0 )); then
        echo 'The number of GPUs must divide the effective batch size of 16.' >&2
        return 2
    else
        accum=$((16 / ranks))
    fi
    mkdir -p "$dest"
    args+=(--cfg-options "model.type=$model_type" "optim_wrapper.accumulative_counts=$accum")
    printf '[%s] %s | GPUs %s | per-GPU batch 1 | accumulation %s | output %s\n' \
        "$(date -Is)" "$mode" "$CUDA_VISIBLE_DEVICES" "$accum" "$dest"
    if (( ranks > 1 )); then
        "$python" -m torch.distributed.run "${distributed_args[@]}" \
            "${args[@]}" --launcher pytorch --find_unused_parameters 2>&1 | tee -a "$dest/console.log"
    else
        "$python" "${args[@]}" 2>&1 | tee -a "$dest/console.log"
    fi
}

if [[ "$action" == pair || "$action" == queue ]]; then
    train control
    train hbs
else
    train "$action"
fi
