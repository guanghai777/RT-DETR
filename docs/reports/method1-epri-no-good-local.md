# EPRI_v11_mirror4_no_good 方法1本机实验

更新时间：2026-12-12T07:41:17+08:00；队列状态：`completed`。

数据：broken / flash / string；train 1200、val(valid) 100、test 88 张。

五组均在本机 RTX 2060 6GB 从零训练；batch=4、workers=1、220 epochs、imgsz=640、AdamW、lr0=1e-4、weight_decay=1e-4、seed=0、AMP off、patience=0；其余参数遵循 train.py --formal。

顺序：M1-000 → M1-111 → M1-100 → M1-010 → M1-001。val 用于选择 best.pt；最终 test 使用同组 best.pt、相同数据配置和输入尺寸。已评价的 best/last 在各 split 的原表中合并列出，并标明权重与完成轮次；val 与 test 分开。best 仍由 val 选择；last 仅作末轮参考。没有同权重类型的基线时，增益列记为“—”。

显示名均有 -local 后缀；算法增益只相对本机同配置 M1-000-local 基线计算。本数据集尚无已纳入的服务器实验。

| 实验 | 状态 | 运行位置 | batch |
|---|---|---|---|
| M1-000-local | completed | 本机 | 4 |
| M1-111-local | completed | 本机 | 4 |
| M1-100-local | completed | 本机 | 4 |
| M1-010-local | completed | 本机 | 4 |
| M1-001-local | completed | 本机 | 4 |

## val（选权重依据）

| 实验 | 权重 | 完成轮次 | P | R | F1 | mAP50 | mAP75 | mAP50-95 | ΔmAP50-95 (pp) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| M1-000-local | best | 208 | 0.7950 | 0.7419 | 0.7658 | 0.7694 | 0.6682 | 0.5982 | +0.00 |
| M1-111-local | best | 148 | 0.8230 | 0.6864 | 0.7422 | 0.7373 | 0.6447 | 0.5657 | -3.26 |
| M1-111-local | last | 220 | 0.8603 | 0.6613 | 0.7385 | 0.7322 | 0.6327 | 0.5611 | — |
| M1-100-local | best | 218 | 0.8818 | 0.7104 | 0.7824 | 0.7696 | 0.6557 | 0.5706 | -2.76 |
| M1-010-local | best | 168 | 0.8736 | 0.6935 | 0.7664 | 0.7646 | 0.6598 | 0.5836 | -1.46 |
| M1-001-local | best | 144 | 0.8327 | 0.7037 | 0.7597 | 0.7683 | 0.6508 | 0.5758 | -2.24 |

![val comparison](../assets/epri-no-good-method1-local/comparison-val.png)

## test（最终评价）

| 实验 | 权重 | 完成轮次 | P | R | F1 | mAP50 | mAP75 | mAP50-95 | ΔmAP50-95 (pp) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| M1-000-local | best | 208 | 0.7618 | 0.6966 | 0.7276 | 0.7065 | 0.4571 | 0.4003 | +0.00 |
| M1-111-local | best | 148 | 0.7617 | 0.6868 | 0.7222 | 0.7121 | 0.4427 | 0.3931 | -0.72 |
| M1-111-local | last | 220 | 0.8008 | 0.6399 | 0.7099 | 0.7125 | 0.4461 | 0.3943 | — |
| M1-100-local | best | 218 | 0.8300 | 0.6876 | 0.7507 | 0.7439 | 0.4837 | 0.4101 | +0.98 |
| M1-010-local | best | 168 | 0.7312 | 0.7082 | 0.7190 | 0.7230 | 0.4733 | 0.4111 | +1.08 |
| M1-001-local | best | 144 | 0.8372 | 0.6676 | 0.7418 | 0.7226 | 0.4772 | 0.4134 | +1.31 |

![test comparison](../assets/epri-no-good-method1-local/comparison-test.png)

## 复现与归档

- 队列命令、各阶段命令、日志、状态与数据检查：`runs/logs/epri-no-good-method1-local-20261210/`。
- 每组 CSV、args.yaml、原生曲线、独立 val/test JSON/CSV：`runs/train/<实验名>/`。
- test/val 混淆矩阵、PR/F1 曲线、paper_data.txt：`runs/val/<实验名>-best-<split>/`。
- 按本次明确要求，不进行每20轮检查点或指标归档；保留完整原生 results.csv。
- 训练正常结束后 best.pt、last.pt 复制到 `weights/EPRI_v11_mirror4_no_good/<实验名>/`，SHA256 核验记录在各组 `archive.json`。
