#!/usr/bin/env bash
# 方法1 · power-defects-9cls 正式评价（基线与完整方法1，串行）
#
# batch/workers 优先读环境变量，其次读 configs/experiments/server.env。
#
# 输出:
#   runs/val/<id>/paper_data.txt / confusion_matrix.png / val_batch*_pred.jpg
#   runs/val/<id>/fps.txt
#   runs/detect/<id>/
set -euo pipefail

cd "$(dirname "$0")/../../.."

PYTHON="${PYTHON:-python}"
SERVER_ENV="configs/experiments/server.env"
ENV_BATCH="${BATCH:-}"
ENV_WORKERS="${WORKERS:-}"
ENV_DEVICE="${DEVICE:-}"
if [[ -f "$SERVER_ENV" ]]; then
    # shellcheck disable=SC1090
    source "$SERVER_ENV"
fi
BATCH="${ENV_BATCH:-${BATCH:-}}"
WORKERS="${ENV_WORKERS:-${WORKERS:-}}"
DEVICE="${ENV_DEVICE:-${DEVICE:-0}}"
IMGSZ="${IMGSZ:-640}"
: "${BATCH:?请先设置 BATCH 或填写 configs/experiments/server.env}"
: "${WORKERS:?请先设置 WORKERS 或填写 configs/experiments/server.env}"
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
