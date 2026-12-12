# 方法1 · EPRI_v11_mirror4 实验配置

> EPRI 四分类方法一的历史复现配置；已完成结果见[结果报告](../../../docs/reports/method1-epri4-power9.md)。当前 M2 三分类方案见[文档导航](../../../docs/README.md)。下文命令仅适用于本目录的数据与模型。

完整背景、验收与风险见 [`docs/archive/method1-epri4-plan.md`](../../../docs/archive/method1-epri4-plan.md)。

## 文件

| 文件 | 用途 |
|---|---|
| `models/M1-000-rtdetr-r18.yaml` | 基线 RT-DETR-R18（4 类） |
| `models/M1-100-c2f-lglb.yaml` | 单模块 A：C2f_LGLB |
| `models/M1-010-rfpn.yaml` | 单模块 B：RFPN |
| `models/M1-001-lrsa.yaml` | 单模块 C：LRSA-AIFI |
| `models/M1-111-full.yaml` | 完整方法1（A+B+C） |
| `experiments.yaml` | 模型/数据/超参/seed/输出目录清单 |
| `train_all.sh` | 5 组串行正式训练 |
| `val_all.sh` | 5 组 test 评价 + FPS + 检测案例 |

## 固定口径

- 数据：`configs/datasets/EPRI_v11_mirror4.yaml`（nc=4：broken/flash/good/string；val=valid，test=test）
- epochs 220、imgsz 640、AdamW、lr0 1e-4、weight_decay 1e-4、seed 0、AMP off、patience 0
- batch/workers：AuToDL_3 最终统一值 batch=16、workers=4；5 组一致
- 从零训练；解码器 `[nc, 256, 300, 4, 8, 3]`

## 快速运行

```bash
# 训练前自检（含 640 forward）
python scripts/check_env.py --model configs/experiments/method1-epri/models/M1-111-full.yaml \
  --data configs/datasets/EPRI_v11_mirror4.yaml --forward --deep

# 服务器检查（batch 扫描后把统一值写入 configs/experiments/server.env）
bash configs/experiments/server_check.sh

# 训练（串行，输出 runs/train/<ID>/，内部使用 --formal）
bash configs/experiments/method1-epri/train_all.sh

# 评价（test split，输出 runs/val/<ID>/paper_data.txt、fps.txt、检测案例）
bash configs/experiments/method1-epri/val_all.sh
```

单组训练/评价命令见实验计划文档第 6、7 节。
