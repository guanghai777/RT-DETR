#!/usr/bin/env bash
# 方法1-EPRI_v11_mirror4 正式评价（5 组，串行）
#
# 用法（项目根目录，先激活项目环境）:
#   bash configs/experiments/method1-epri/val_all.sh
#   BATCH=4 DEVICE=0 bash configs/experiments/method1-epri/val_all.sh
#
# 输出:
#   runs/val/<id>/paper_data.txt      P/R/F1/mAP50/mAP75/mAP50-95 + Params/GFLOPs/FPS
#   runs/val/<id>/fps.txt             tools/get_FPS.py 的延迟/FPS
#   runs/val/<id>/confusion_matrix.png / val_batch*_pred.jpg 等
#   runs/detect/<id>/                 测试集检测案例可视化
#
# 注意: 训练中 best.pt 由 valid 选出；这里 --split test 只用于最终评价。
set -euo pipefail

cd "$(dirname "$0")/../../.."

PYTHON="${PYTHON:-python}"
BATCH="${BATCH:-4}"
DEVICE="${DEVICE:-0}"
WORKERS="${WORKERS:-1}"
IMGSZ="${IMGSZ:-640}"
DATA="configs/datasets/EPRI_v11_mirror4.yaml"
TEST_IMAGES="datasets/EPRI_v11_mirror4/test/images"

EXPS=("M1-000" "M1-100" "M1-010" "M1-001" "M1-111")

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
