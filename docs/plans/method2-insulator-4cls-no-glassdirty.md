# 方法二 · M2-S1/S2/S3 与 S4/S5 · insulator-4cls-no-glassdirty 本机运行方案

> 版本：2026-12-14  
> 数据集：insulator-4cls-no-glassdirty（insulator / broken_disc / Glass_Loss / pollution-flashover，4 类）  
> 运行位置：本机 `local`（RTX 2060 5.6GiB，14GiB RAM，无 swap）  
> 初始队列：M2-S1、M2-S2、M2-S3；后续授权队列：M2-S4、M2-S5。每组一次 220 epoch 正式训练，S4/S5 在 S3 完成后执行。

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

## 4. S4/S5 后续正式实验

2026-12-16 用户最终指定 S4/S5 直接训练 **220 轮**，替代先前 150/200 轮描述。
独立清单为 `configs/experiments/method2-insulator-4cls-no-glassdirty/experiments-s4-s5.yaml`；
原 S1/S2/S3 清单、网络及活动进程保持原样。S4/S5 的 batch=4、workers=1、imgsz=640、
device=0、AdamW、seed=0、AMP=False、deterministic=True，其余参数与本页固定参数相同。
从 YAML 随机初始化。P2/P3 融合实现见[结构说明](method2-s4-s5-implementation.md)。

- S4：P2=C2f_LSBlock，P3=C2f，P4/P5=C2f_LGLB（1/3），Encoder=LRSA。
- S5：同 S4，在第9层融合 P2（层2）与 P3（层4），融合特征作为 RFPN 的 P3 输入。
  P5（层8）经第10层投影进入第11层 LRSA。
- 两组 RFPN 均保持方法一 SNI/RepC3/GSConvE 结构；原始 RTDETRDecoder 参数为
  `[nc, 256, 300, 4, 8, 3]`，仅接收 P3/P4/P5；类别数为4。
- 队列从清单读取轮次，检查 CSV 的1至220连续行和23个实际阶段权重的 checkpoint epoch+1，
  归档 best/last 共25份权重及 SHA256；不要求超出实际轮次的检查点。
- 预检新增对整个 RFPN 连接、P5→LRSA 与 P2/P3 融合来源的检查，并记录源码 SHA256。
  正式队列核验预检对应提交、源码、环境、batch、device 与全部模型通过状态。

为保护正在根工作目录运行的 S3，本轮在独立 worktree
`/home/pan/project/rtdetr-improve-m2-s4-s5` 的 `feature/m2-s4-s5` 分支工作。
其 `runs/`、目标数据目录和该数据集权重目录连接到原工程的实际产物目录；
共享 `runs/local-series.lock`，防止两个队列重叠训练。数据及已有实验均不复制或迁移。
所有命令使用已验证的 `/home/pan/miniconda3/envs/rtdetr/bin/python`；
`LD_LIBRARY_PATH` 沿用正在训练的 S3 环境中的已验证驱动库路径。

`run_method2_followup.py` 仅在前序队列显示所有组训练、val/test、归档全部完成且释放锁后，
依次执行 CUDA 预检（两模型 forward/loss/backward/AdamW）、formal dry-run、正式串行队列。
正式队列使用刚生成的 `runs/local-check/method2-s4-s5-b4.json`，不重复预检。
S4 train→val→test→归档，随后 S5 train→val→test→归档；任一阶段失败即停止。
已有结果和预检 JSON 均拒绝覆盖。

```bash
# 在上述 worktree，继承已验证的 LD_LIBRARY_PATH；<queue-name> 使用北京时间命名。
/home/pan/miniconda3/envs/rtdetr/bin/python -u scripts/run_method2_followup.py \
  --after-status /home/pan/project/rtdetr-improve/runs/logs/method2-insulator-4cls-no-glassdirty-b4-local-20261214-235234/status.json \
  --config configs/experiments/method2-insulator-4cls-no-glassdirty/experiments-s4-s5.yaml \
  --batch 4 --workers 1 --device 0 \
  --log-root runs/logs/<queue-name>
```

跟随任务状态位于 `<queue-name>/followup-status.json`，含命令、PID、环境位置、阶段起止时间和退出码；
正式训练队列在 `<queue-name>/series/status.json`，每组训练/val/test日志在同目录。
依赖失败或活动进程消失而未记录完成时停止，不擅自重启 S3。

五组评估结果汇总在[同数据集合并报告第15节](../reports/insulator-4cls-ng-combined.md#15-方法二-m2-s1-至-s5-本机结果)。S4/S5 的原始对比导出保存在 `docs/assets/insulator-4cls-no-glassdirty/method2-s4-s5/`，包括独立 val/test 总体与逐类 CSV、
PR/F1/混淆矩阵并排图、复杂度对比及摘要 JSON。指标读取各自 `paper_data.txt`；
展示全部四类及三个缺陷类的宏平均 P/R/F1/AP，结合 Precision/Recall/F1、逐缺陷类及计算成本比较，
不以 mAP50 单项判优。没有实际完成训练时，不产生或声称存在最终指标。
