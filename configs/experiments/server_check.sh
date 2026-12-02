#!/usr/bin/env bash
# 服务器训练前检查（不启动正式训练）
#
# 当前正式范围：EPRI 5 组（power-defects 实验暂停）。
# 最终统一值：batch=16、workers=4（AuToDL_3 实测；32 OOM，24 冒烟余量过小）。
#
# 流程:
#   1) EPRI 数据集 + 模型 640 forward 自检；
#   2) EPRI 五组配置加载 / nc；
#   3) 五组在 batch=16/workers=4 下做 640 forward+backward 显存检查；
#   4) 五组各跑 1 epoch 实际数据冒烟训练；
#   全部通过 -> 确认 16/4 可用，不扫描其他 batch。
#   若失败 -> 才扫描 8/4 作为备用。
#
# 用法:
#   bash configs/experiments/server_check.sh
#   bash configs/experiments/server_check.sh --no-smoke
#   bash configs/experiments/server_check.sh --sweep
#   bash configs/experiments/server_check.sh --with-pd9   # PD9 数据上传后再启用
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
BATCH="${ENV_BATCH:-${BATCH:-16}}"
WORKERS="${ENV_WORKERS:-${WORKERS:-4}}"
DEVICE="${ENV_DEVICE:-${DEVICE:-0}}"

SMOKE=1
FORCE_SWEEP=0
INCLUDE_PD9=0
for arg in "$@"; do
    case "$arg" in
        --no-smoke) SMOKE=0 ;;
        --sweep) FORCE_SWEEP=1 ;;
        --smoke) SMOKE=1 ;;
        --with-pd9) INCLUDE_PD9=1 ;;
        *) echo "unknown option: $arg" >&2; exit 2 ;;
    esac
done

if [[ "$INCLUDE_PD9" == "1" ]]; then
    SCOPE="all"
    SCOPE_LABEL="EPRI 5 组 + PD9 2 组"
else
    SCOPE="epri"
    SCOPE_LABEL="EPRI 5 组"
fi

mkdir -p runs/server-check runs/logs

if [[ "$FORCE_SWEEP" == "1" ]]; then
    echo ">>> 强制候选 batch 扫描（$SCOPE_LABEL）"
    "$PYTHON" scripts/check_formal_models.py \
        --batches 24 16 8 4 --sweep-ids "$SCOPE" --device "$DEVICE" \
        --json-out runs/server-check/batch-sweep.json
    echo ">>> 扫描完成：safe_batches 要求该 batch 下所有被扫描组都 ok。"
    exit 0
fi

echo ">>> 1/4 EPRI 数据集 + 模型 640 forward"
"$PYTHON" scripts/check_env.py \
    --model configs/experiments/method1-epri/models/M1-111-full.yaml \
    --data configs/datasets/EPRI_v11_mirror4.yaml \
    --forward --deep --device "$DEVICE"

if [[ "$INCLUDE_PD9" == "1" ]]; then
    echo ">>> 1b/4 power-defects 数据集 + 模型 640 forward"
    "$PYTHON" scripts/check_env.py \
        --model configs/experiments/method1-power-defects/models/M1-111-full-9cls.yaml \
        --data configs/datasets/power-defects-9cls.yaml \
        --forward --deep --device "$DEVICE"
fi

echo ">>> 2/4 $SCOPE_LABEL 加载 / nc"
"$PYTHON" scripts/check_formal_models.py --no-backward --ids "$SCOPE"

echo ">>> 3/4 $SCOPE_LABEL 在 batch=$BATCH workers=$WORKERS 下 forward/backward"
if ! "$PYTHON" scripts/check_formal_models.py \
        --batch "$BATCH" --ids "$SCOPE" --device "$DEVICE" \
        --json-out "runs/server-check/models-b${BATCH}.json"; then
    echo ">>> batch=$BATCH 显存检查未通过；进入备用 batch 扫描"
    "$PYTHON" scripts/check_formal_models.py \
        --batches 8 4 --sweep-ids "$SCOPE" --device "$DEVICE" \
        --json-out runs/server-check/batch-sweep.json
    echo ">>> 请根据 safe_batches 选择统一值，更新 server.env 和 experiments.yaml 后重跑。"
    exit 1
fi

if [[ "$SMOKE" == "0" ]]; then
    echo ">>> 4/4 已跳过冒烟训练（--no-smoke）"
    echo ">>> batch=$BATCH workers=$WORKERS 显存检查通过；正式采用前仍需跑实际数据冒烟。"
    exit 0
fi

echo ">>> 4/4 实际数据 1 epoch 冒烟训练（$SCOPE_LABEL, batch=$BATCH workers=$WORKERS）"
SMOKE_IDS=("M1-000" "M1-100" "M1-010" "M1-001" "M1-111")
if [[ "$INCLUDE_PD9" == "1" ]]; then
    SMOKE_IDS+=("PD9-M1-000" "PD9-M1-111")
fi
SMOKE_OK=1
for id in "${SMOKE_IDS[@]}"; do
    case "$id" in
        M1-000) MODEL="configs/experiments/method1-epri/models/M1-000-rtdetr-r18.yaml" ;;
        M1-100) MODEL="configs/experiments/method1-epri/models/M1-100-c2f-lglb.yaml" ;;
        M1-010) MODEL="configs/experiments/method1-epri/models/M1-010-rfpn.yaml" ;;
        M1-001) MODEL="configs/experiments/method1-epri/models/M1-001-lrsa.yaml" ;;
        M1-111) MODEL="configs/experiments/method1-epri/models/M1-111-full.yaml" ;;
        PD9-M1-000) MODEL="configs/experiments/method1-power-defects/models/M1-000-rtdetr-r18-9cls.yaml" ;;
        PD9-M1-111) MODEL="configs/experiments/method1-power-defects/models/M1-111-full-9cls.yaml" ;;
        *) echo "unknown smoke id: $id" >&2; exit 1 ;;
    esac
    if [[ "$id" == PD9-* ]]; then
        DATA="configs/datasets/power-defects-9cls.yaml"
    else
        DATA="configs/datasets/EPRI_v11_mirror4.yaml"
    fi

    echo ">>> smoke [$id] $MODEL"
    if ! "$PYTHON" train.py \
        --model "$MODEL" \
        --data "$DATA" \
        --epochs 1 --batch "$BATCH" --workers "$WORKERS" --device "$DEVICE" \
        --optimizer AdamW --lr0 0.0001 --weight-decay 0.0001 \
        --lrf 1.0 --momentum 0.9 --warmup-epochs 2000 --warmup-momentum 0.8 \
        --warmup-bias-lr 0.1 --no-cos-lr --close-mosaic 0 \
        --seed 0 --patience 0 --no-amp --deterministic \
        --name "smoke_server_$id" 2>&1 | tee "runs/logs/smoke_server_$id.log"; then
        SMOKE_OK=0
        echo ">>> smoke [$id] 失败，停止冒烟"
        break
    fi
done

if [[ "$SMOKE_OK" == "1" ]]; then
    echo ">>> 全部通过：确认 batch=$BATCH workers=$WORKERS 可用于正式实验。"
    exit 0
fi

echo ">>> batch=$BATCH 实际数据冒烟未通过；进入备用 batch 扫描"
"$PYTHON" scripts/check_formal_models.py \
    --batches 8 4 --sweep-ids "$SCOPE" --device "$DEVICE" \
    --json-out runs/server-check/batch-sweep.json
echo ">>> 请根据 safe_batches 选择统一值，更新 server.env 和 experiments.yaml 后重跑。"
exit 1
