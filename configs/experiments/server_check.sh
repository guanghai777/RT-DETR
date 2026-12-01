#!/usr/bin/env bash
# 服务器训练前检查（不启动正式训练）
#
# 用法（项目根目录，先激活环境）:
#   bash configs/experiments/server_check.sh
#   BATCH=16 WORKERS=8 DEVICE=0 bash configs/experiments/server_check.sh --smoke
#
# 流程:
#   1) EPRI / power-defects 数据集 + 模型 640 forward 自检；
#   2) 七组配置只构建、核对 nc；
#   3) server.env 未填 batch/workers 时，扫描候选 batch 并退出；
#      已填时，在最终 batch 下测试七组 forward/backward 显存；
#   4) --smoke（或 SMOKE=1）时，两个数据集各跑 1 epoch 冒烟训练。
set -euo pipefail

cd "$(dirname "$0")/../.."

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

SMOKE="${SMOKE:-0}"
if [[ "${1:-}" == "--smoke" ]]; then
    SMOKE=1
fi

mkdir -p runs/server-check

echo ">>> 1/4 数据集 + 模型 640 forward"
"$PYTHON" scripts/check_env.py \
    --model configs/experiments/method1-epri/models/M1-111-full.yaml \
    --data configs/datasets/EPRI_v11_mirror4.yaml \
    --forward --deep --device "$DEVICE"
"$PYTHON" scripts/check_env.py \
    --model configs/experiments/method1-power-defects/models/M1-111-full-9cls.yaml \
    --data configs/datasets/power-defects-9cls.yaml \
    --forward --deep --device "$DEVICE"

echo ">>> 2/4 七组配置加载 / nc"
"$PYTHON" scripts/check_formal_models.py --no-backward

if [[ -z "$BATCH" || -z "$WORKERS" ]]; then
    echo ">>> 3/4 server.env 未填写 BATCH/WORKERS，开始候选 batch 扫描"
    "$PYTHON" scripts/check_formal_models.py \
        --batches 32 24 16 8 4 --device "$DEVICE" \
        --json-out runs/server-check/batch-sweep.json
    echo ">>> 扫描完成：请把所有 7 组都能跑通且留有余量的 BATCH/WORKERS"
    echo "    写入 configs/experiments/server.env，然后重新执行本脚本。"
    exit 0
fi

echo ">>> 3/4 最终 batch=$BATCH workers=$WORKERS 下测试七组 forward/backward"
"$PYTHON" scripts/check_formal_models.py \
    --batch "$BATCH" --device "$DEVICE" \
    --json-out "runs/server-check/models-b${BATCH}.json"

if [[ "$SMOKE" == "1" ]]; then
    echo ">>> 4/4 冒烟训练（1 epoch，不是正式训练）"
    "$PYTHON" train.py \
        --model configs/experiments/method1-epri/models/M1-111-full.yaml \
        --data configs/datasets/EPRI_v11_mirror4.yaml \
        --epochs 1 --batch "$BATCH" --workers "$WORKERS" --device "$DEVICE" \
        --optimizer AdamW --lr0 0.0001 --weight-decay 0.0001 \
        --seed 0 --patience 0 --no-amp --deterministic \
        --name smoke_server_M1-111
    "$PYTHON" train.py \
        --model configs/experiments/method1-power-defects/models/M1-111-full-9cls.yaml \
        --data configs/datasets/power-defects-9cls.yaml \
        --epochs 1 --batch "$BATCH" --workers "$WORKERS" --device "$DEVICE" \
        --optimizer AdamW --lr0 0.0001 --weight-decay 0.0001 \
        --seed 0 --patience 0 --no-amp --deterministic \
        --name smoke_server_PD9-M1-111
else
    echo ">>> 4/4 跳过冒烟训练；需要时运行: bash $0 --smoke"
fi
