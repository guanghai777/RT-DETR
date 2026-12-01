#!/usr/bin/env bash
# 方法1 · power-defects-9cls 正式训练（基线与完整方法1，串行）
#
# 用法（项目根目录，先激活项目环境）:
#   bash configs/experiments/method1-power-defects/train_all.sh
#   BATCH=4 WORKERS=1 DEVICE=0 bash configs/experiments/method1-power-defects/train_all.sh
set -euo pipefail

cd "$(dirname "$0")/../../.."

PYTHON="${PYTHON:-python}"
BATCH="${BATCH:-4}"
DEVICE="${DEVICE:-0}"
EPOCHS="${EPOCHS:-220}"
WORKERS="${WORKERS:-1}"
IMGSZ="${IMGSZ:-640}"
DATA="configs/datasets/power-defects-9cls.yaml"
MODEL_DIR="configs/experiments/method1-power-defects/models"

EXPS=("PD9-M1-000" "PD9-M1-111")
mkdir -p runs/logs

for id in "${EXPS[@]}"; do
    case "$id" in
        PD9-M1-000) MODEL="$MODEL_DIR/M1-000-rtdetr-r18-9cls.yaml" ;;
        PD9-M1-111) MODEL="$MODEL_DIR/M1-111-full-9cls.yaml" ;;
        *) echo "unknown experiment: $id" >&2; exit 1 ;;
    esac

    if [[ -d "runs/train/$id" ]]; then
        echo "[skip] runs/train/$id 已存在；请先移走或改名，避免结果混淆" >&2
        exit 1
    fi

    echo ">>> [$id] model=$MODEL data=$DATA batch=$BATCH epochs=$EPOCHS"
    "$PYTHON" train.py \
        --formal \
        --model "$MODEL" \
        --data "$DATA" \
        --epochs "$EPOCHS" \
        --batch "$BATCH" \
        --imgsz "$IMGSZ" \
        --workers "$WORKERS" \
        --device "$DEVICE" \
        --optimizer AdamW \
        --lr0 0.0001 \
        --weight-decay 0.0001 \
        --seed 0 \
        --patience 0 \
        --no-amp \
        --deterministic \
        --fraction 1.0 \
        --name "$id" 2>&1 | tee "runs/logs/$id-$(date +%Y%m%d-%H%M%S).log"
done
