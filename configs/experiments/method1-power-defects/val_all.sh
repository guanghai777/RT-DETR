#!/usr/bin/env bash
# 方法1 · power-defects-9cls 正式评价（基线与完整方法1，串行）
#
# 输出:
#   runs/val/<id>/paper_data.txt / confusion_matrix.png / val_batch*_pred.jpg
#   runs/val/<id>/fps.txt
#   runs/detect/<id>/
set -euo pipefail

cd "$(dirname "$0")/../../.."

PYTHON="${PYTHON:-python}"
BATCH="${BATCH:-4}"
DEVICE="${DEVICE:-0}"
WORKERS="${WORKERS:-1}"
IMGSZ="${IMGSZ:-640}"
DATA="configs/datasets/power-defects-9cls.yaml"
TEST_IMAGES="datasets/power-defects-9cls/images/test"

EXPS=("PD9-M1-000" "PD9-M1-111")

for id in "${EXPS[@]}"; do
    W="runs/train/$id/weights/best.pt"
    if [[ ! -f "$W" ]]; then
        echo "[skip] $W 不存在" >&2
        continue
    fi

    echo ">>> [$id] val(test split)"
    "$PYTHON" val.py \
        --weights "$W" \
        --data "$DATA" \
        --split test \
        --batch "$BATCH" \
        --imgsz "$IMGSZ" \
        --workers "$WORKERS" \
        --name "$id"

    echo ">>> [$id] FPS"
    "$PYTHON" tools/get_FPS.py \
        --weights "$W" \
        --batch 1 \
        --imgs 640 640 \
        --device "$DEVICE" | tee "runs/val/$id/fps.txt"

    echo ">>> [$id] detection cases"
    "$PYTHON" detect.py \
        --weights "$W" \
        --source "$TEST_IMAGES" \
        --imgsz "$IMGSZ" \
        --name "$id"
done
