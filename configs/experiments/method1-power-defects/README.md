# 方法1 · power-defects-9cls 实验配置

9 类电力缺陷数据集上的 0718 方法1复现准备。数据集与 EPRI 四分类实验相互独立，
不要混用模型 YAML 或输出目录。

## 文件

| 文件 | 用途 |
|---|---|
| `models/M1-000-rtdetr-r18-9cls.yaml` | 基线 RT-DETR-R18（9 类） |
| `models/M1-111-full-9cls.yaml` | 完整方法1（9 类） |
| `experiments.yaml` | 数据/超参/seed/输出目录清单 |
| `train_all.sh` | 2 组串行正式训练 |
| `val_all.sh` | 2 组 test 评价 + FPS + 检测案例 |

## 固定口径

- 数据：`configs/datasets/power-defects-9cls.yaml`（nc=9，正常映射 train/val/test）
- epochs 220、imgsz 640、AdamW、lr0 1e-4、weight_decay 1e-4、seed 0、AMP off、patience 0
- batch/workers：优先 batch=32、workers=4（与论文一致）；由 `configs/experiments/server.env` 统一，2 组一致；仅当显存+冒烟失败时才降低
- 从零训练；解码器 `[nc, 256, 300, 4, 8, 3]`

## 快速运行

```bash
# 训练前自检（含 640 forward）
python scripts/check_env.py \
  --model configs/experiments/method1-power-defects/models/M1-111-full-9cls.yaml \
  --data configs/datasets/power-defects-9cls.yaml --forward --deep

# 服务器检查（batch 扫描后把统一值写入 configs/experiments/server.env）
bash configs/experiments/server_check.sh

# 训练（内部使用 --formal）
bash configs/experiments/method1-power-defects/train_all.sh

# 评价
bash configs/experiments/method1-power-defects/val_all.sh
```

单组训练示例：

```bash
python train.py --formal \
  --model configs/experiments/method1-power-defects/models/M1-111-full-9cls.yaml \
  --data configs/datasets/power-defects-9cls.yaml \
  --batch <B> --workers <W> --device 0 --name PD9-M1-111
```
