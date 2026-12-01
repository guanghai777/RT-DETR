#!/usr/bin/env bash
# 方法1-EPRI_v11_mirror4 正式训练（5 组，串行）
#
# 用法（项目根目录，先激活项目环境）:
#   bash configs/experiments/method1-epri/train_all.sh
#   BATCH=16 WORKERS=8 DEVICE=0 bash configs/experiments/method1-epri/train_all.sh
#
# batch/workers 不在脚本里写死：优先读环境变量，其次读
# configs/experiments/server.env（服务器显存/内存测试后填写）。
# 七组实验必须使用同一组值。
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
EPOCHS="${EPOCHS:-220}"
IMGSZ="${IMGSZ:-640}"
: "${BATCH:?请先做服务器显存测试，设置 BATCH 或填写 configs/experiments/server.env}"
: "${WORKERS:?请先做服务器 dataloader 测试，设置 WORKERS 或填写 configs/experiments/server.env}"
DATA="configs/datasets/EPRI_v11_mirror4.yaml"
MODEL_DIR="configs/experiments/method1-epri/models"

EXPS=("M1-000" "M1-100" "M1-010" "M1-001" "M1-111")
mkdir -p runs/logs

for id in "${EXPS[@]}"; do
    case "$id" in
        M1-000) MODEL="$MODEL_DIR/M1-000-rtdetr-r18.yaml" ;;
        M1-100) MODEL="$MODEL_DIR/M1-100-c2f-lglb.yaml" ;;
        M1-010) MODEL="$MODEL_DIR/M1-010-rfpn.yaml" ;;
        M1-001) MODEL="$MODEL_DIR/M1-001-lrsa.yaml" ;;
        M1-111) MODEL="$MODEL_DIR/M1-111-full.yaml" ;;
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
