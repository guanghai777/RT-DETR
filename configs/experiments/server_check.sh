#!/usr/bin/env bash
# 服务器训练前检查（不启动正式训练）
#
# 默认策略：优先沿用 0718 论文条件 batch=32、workers=4。
#   1) 数据集 + 模型 640 forward 自检；
#   2) 七组配置加载 / nc；
#   3) 七组在 batch=32/workers=4 下做 640 forward+backward 显存检查；
#   4) 七组各跑 1 epoch 实际数据冒烟训练；
#   全部通过 -> 直接采用 batch=32、workers=4，不再扫描其他 batch。
#   batch=32 显存或冒烟失败 -> 才扫描 24/16/8/4 作为备用，并提示修改 server.env。
#
# 用法（项目根目录，先激活环境）:
#   bash configs/experiments/server_check.sh              # 默认 32/4 + 七组冒烟
#   bash configs/experiments/server_check.sh --no-smoke   # 只做显存检查，不冒烟
#   bash configs/experiments/server_check.sh --sweep      # 强制候选 batch 扫描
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
# 正式实验优先 32/4；server.env 或环境变量可覆盖
BATCH="${ENV_BATCH:-${BATCH:-32}}"
WORKERS="${ENV_WORKERS:-${WORKERS:-4}}"
DEVICE="${ENV_DEVICE:-${DEVICE:-0}}"

SMOKE=1
FORCE_SWEEP=0
for arg in "$@"; do
    case "$arg" in
        --no-smoke) SMOKE=0 ;;
        --sweep) FORCE_SWEEP=1 ;;
        --smoke) SMOKE=1 ;;
        *) echo "unknown option: $arg" >&2; exit 2 ;;
    esac
done

mkdir -p runs/server-check runs/logs

if [[ "$FORCE_SWEEP" == "1" || -z "$BATCH" || -z "$WORKERS" ]]; then
    echo ">>> 候选 batch 扫描（备用模式）"
    "$PYTHON" scripts/check_formal_models.py \
        --batches 24 16 8 4 --device "$DEVICE" \
        --json-out runs/server-check/batch-sweep.json
    echo ">>> 扫描完成：safe_batches 要求该 batch 下七组全部 ok。"
    echo "    选择后写入 configs/experiments/server.env 与两个 experiments.yaml。"
    exit 0
fi

echo ">>> 1/4 数据集 + 模型 640 forward（EPRI / power-defects）"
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

echo ">>> 3/4 七组在 batch=$BATCH workers=$WORKERS 下 forward/backward"
if ! "$PYTHON" scripts/check_formal_models.py \
        --batch "$BATCH" --device "$DEVICE" \
        --json-out "runs/server-check/models-b${BATCH}.json"; then
    echo ">>> batch=$BATCH 显存检查未通过；进入备用 batch 扫描"
    "$PYTHON" scripts/check_formal_models.py \
        --batches 24 16 8 4 --device "$DEVICE" \
        --json-out runs/server-check/batch-sweep.json
    echo ">>> 请根据 safe_batches 选择统一值，更新 server.env 和 experiments.yaml 后重跑。"
    exit 1
fi

if [[ "$SMOKE" == "0" ]]; then
    echo ">>> 4/4 已跳过冒烟训练（--no-smoke）"
    echo ">>> batch=$BATCH workers=$WORKERS 显存检查通过；正式采用前仍需跑实际数据冒烟。"
    exit 0
fi

echo ">>> 4/4 七组实际数据 1 epoch 冒烟训练（batch=$BATCH workers=$WORKERS）"
SMOKE_IDS=("M1-000" "M1-100" "M1-010" "M1-001" "M1-111" "PD9-M1-000" "PD9-M1-111")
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
        echo ">>> smoke [$id] 失败，停止七组冒烟"
        break
    fi
done

if [[ "$SMOKE_OK" == "1" ]]; then
    echo ">>> 全部通过：采用 batch=$BATCH workers=$WORKERS，无需扫描其他 batch。"
    exit 0
fi

echo ">>> batch=$BATCH 实际数据冒烟未通过；进入备用 batch 扫描"
"$PYTHON" scripts/check_formal_models.py \
    --batches 24 16 8 4 --device "$DEVICE" \
    --json-out runs/server-check/batch-sweep.json
echo ">>> 请根据 safe_batches 选择统一值，更新 server.env 和 experiments.yaml 后重跑。"
exit 1
