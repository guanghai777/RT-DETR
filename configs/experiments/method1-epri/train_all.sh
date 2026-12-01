#!/usr/bin/env bash
# 方法1-EPRI_v11_mirror4 正式训练（5 组，串行）
#
# 用法（项目根目录，先激活项目环境）:
#   bash configs/experiments/method1-epri/train_all.sh
#   BATCH=4 WORKERS=1 DEVICE=0 bash configs/experiments/method1-epri/train_all.sh
#
# 说明:
#   - 所有组共用同一 batch / epochs / 超参，禁止逐组调参；
#   - 每组都显式指定 model 和 data，避免误用默认 7 类 insulator.yaml；
#   - runs/train/<id> 已存在时直接退出，防止覆盖正式结果。
set -euo pipefail

cd "$(dirname "$0")/../../.."

PYTHON="${PYTHON:-python}"
BATCH="${BATCH:-4}"
DEVICE="${DEVICE:-0}"
EPOCHS="${EPOCHS:-220}"
WORKERS="${WORKERS:-1}"  # 本机 14GiB/0 swap，workers>=2 会被 oomd 杀
IMGSZ="${IMGSZ:-640}"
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
