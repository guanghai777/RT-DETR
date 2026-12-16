# 方法二 · M2-S1/S2/S3 · insulator-4cls-no-glassdirty 本机运行

模型来自 `../method2-epri-no-good/models/`，仅将 `nc` 改为 4；类别顺序为 `insulator`、`broken_disc`、`Glass_Loss`、`pollution-flashover`。结构矩阵、LRSA-DPB 定义与冻结参数沿用[方法二三组主体方案](../../../docs/plans/method2-epri-no-good.md)，本数据集的本机执行口径见[本机运行方案](../../../docs/plans/method2-insulator-4cls-no-glassdirty.md)。

- 数据配置：`configs/datasets/insulator-4cls-no-glassdirty.yaml`（train 1397 / val 172 / test 174 张）。
- 预检：`scripts/check_method2_models.py --config configs/experiments/method2-insulator-4cls-no-glassdirty/experiments.yaml ...`
- 队列：`scripts/run_method2_local_series.py`（串行 M2-S1 → M2-S2 → M2-S3，每组训练后评价 best.pt 的 val/test 并归档 25 份权重）。
- 不修改 EPRI 三分类模型 YAML、Method-1 配置、`train.py` 全局超参或数据划分。

- S4/S5 独立清单：`experiments-s4-s5.yaml`，最终授权每组220轮；网络按清单保持。
- 后续执行：`scripts/run_method2_followup.py` 等 S3 完成后依次预检、dry-run、S4/S5训练/val/test/归档，
  并输出同数据集合并报告，详见[本机方案第4节](../../../docs/plans/method2-insulator-4cls-no-glassdirty.md#4-s4s5-后续正式实验)。
