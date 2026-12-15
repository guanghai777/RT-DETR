# 方法二 · M2-S1/S2/S3 · insulator-4cls-no-glassdirty 本机运行方案

> 版本：2026-12-14  
> 数据集：insulator-4cls-no-glassdirty（insulator / broken_disc / Glass_Loss / pollution-flashover，4 类）  
> 运行位置：本机 `local`（RTX 2060 5.6GiB，14GiB RAM，无 swap）  
> 实验范围：只做 M2-S1、M2-S2、M2-S3 三组，本地每组一次 220 epoch 正式训练。

## 1. 与 EPRI 方法二方案的关系

网络结构、LRSA-DPB 实现定义、冻结训练超参和检查点规则与 [EPRI 方法二三组主体方案](method2-epri-no-good.md) 相同，只在本地数据 `insulator-4cls-no-glassdirty` 上运行：

- 模型 YAML 位于 `configs/experiments/method2-insulator-4cls-no-glassdirty/models/`，由 EPRI 三分类模型派生，仅把 `nc` 改为 4，网络结构不变。
- 数据配置为 `configs/datasets/insulator-4cls-no-glassdirty.yaml`：train 1397 / val 172 / test 174 张图，4 类，沿用既有划分。
- 三组关系不变：S1→S2 观察 LRSA → LRSA-DPB；S2→S3 观察 P2 C2f → C2f_LSBlock。
- 不修改 EPRI 三分类配置、Method-1 配置、数据划分、`train.py` 全局超参或 `ultralytics/cfg/default.yaml`。

## 2. 本机固定参数

| 参数 | 设置 |
|---|---:|
| 运行名 | `M2-S1-insulator-4cls-no-glassdirty-b4-local`（S2/S3 同格式） |
| Epochs | 220 |
| imgsz | 640 |
| Batch | 4（三组统一，已通过 640 forward/backward/AdamW 预检） |
| Workers | 1 |
| Device | 0 |
| Optimizer | AdamW，lr0=1e-4，weight_decay=1e-4，lrf=1.0，momentum=0.9 |
| Warmup | 2000 iterations，momentum 0.8，bias_lr 0.1 |
| cos_lr / close_mosaic / patience | false / 0 / 0 |
| seed / AMP / deterministic / fraction | 0 / false / true / 1.0 |
| 初始化 | YAML 随机初始化，不加载预训练权重 |
| save_period | 20（140轮及以前每20轮；140轮后每5轮，按实际完成轮次） |

本机预检记录：`runs/local-check/method2-insulator-4cls-no-glassdirty-b4-local.json`，日志 `runs/logs/method2-insulator-4cls-no-glassdirty-b4-local-preflight-20261214-235152.log`；三组预检峰值显存 3.44 / 3.50 / 3.718 GB，均通过。

## 3. 执行流程与产物

队列脚本 `scripts/run_method2_local_series.py` 按 M2-S1 → M2-S2 → M2-S3 串行执行；每组完成训练后核验 23 份阶段权重（20、40……140、145……220）、`best.pt`、`last.pt`，归档并核对 SHA256，再用同一 `best.pt` 分别评价 val 与 test，失败即停止且不覆盖已有目录。

```bash
export LD_LIBRARY_PATH=/home/pan/.cache/rtdetr-nvidia-595.91.07/extracted/usr/lib/x86_64-linux-gnu${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
/home/pan/miniconda3/envs/rtdetr/bin/python scripts/run_method2_local_series.py --dry-run
/home/pan/miniconda3/envs/rtdetr/bin/python -u scripts/run_method2_local_series.py --batch 4 --workers 1
```

- 训练目录：`runs/train/<运行名>/`
- 评价目录：`runs/val/<运行名>-best-val/`、`runs/val/<运行名>-best-test/`
- 权重归档：`weights/insulator-4cls-no-glassdirty/<运行名>/`（best/last、23 份阶段权重、`milestones.csv`、`results.csv`、`archive.json`）
- 队列状态与日志：`runs/logs/method2-insulator-4cls-no-glassdirty-b4-local-<YYYYMMDD-HHMMSS>/`（`status.json`、`preflight.json`、每组 train/val/test 原生日志）

每轮查看原生日志完整块：

```bash
/home/pan/miniconda3/envs/rtdetr/bin/python scripts/view_epoch_log.py \
  runs/logs/method2-insulator-4cls-no-glassdirty-b4-local-<YYYYMMDD-HHMMSS>/status.json --last 5 --follow
```

val（选权重）与 test（最终评价）指标分表记录；本机报告显示名统一为 `M2-S1-local`、`M2-S2-local`、`M2-S3-local`。结果汇总在[绝缘子四类合并分析](../reports/insulator-4cls-ng-combined.md)第15节。
