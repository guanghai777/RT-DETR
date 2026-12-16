# 已入库的评价结果

本目录保存按2026-12-13用户指定范围选入Git的评价结果，保留原始目录名和文件内容。`val`用于选权重或独立重评，`test`为最终评价；各自结果保留在独立目录，目录中的`b`字段表示训练batch。

| 数据集 | 评价目录 | 文件数 |
| --- | ---: | ---: |
| `EPRI_v11_mirror4_no_good`，broken / flash / string 三类 | 20 | 152 |
| `insulator-4cls-no-glassdirty`，去Glass_Dirty的绝缘子四类 | 42 | 326 |
| 合计 | 62 | 478 |

其中val、test各239个文件；文件类型为372张曲线/混淆矩阵PNG、62份原生`paper_data.txt`和44份已有`metrics.json`。完整路径、数据集、split、权重类型、字节数及SHA256见[manifest.csv](manifest.csv)。本次不重新训练、评价或补造缺失的JSON，指标保留原生精度。

2026-12-15 增补 `M2-S1/S2-insulator-4cls-no-glassdirty-b4-local-best-{val,test}` 4 个目录、28 个文件（每目录 6 张曲线/混淆矩阵 PNG + 1 份 `paper_data.txt`，继续排除 `val_batch*` 图）。

2026-12-16 增补 `M2-S3/S4/S5-insulator-4cls-no-glassdirty-b4-local-best-{val,test}` 6 个目录、42 个文件。每个目录保存原生 `paper_data.txt`、P/R/PR/F1 曲线和普通、归一化混淆矩阵。

按用户要求排除：

- 九类电力缺陷数据集的全部评价结果。
- 含broken / flash / good / string的EPRI四类数据集评价结果。
- 纳入数据集中所有`val_batch*_labels.jpg`与`val_batch*_pred.jpg`批次对比图。

排除仅影响Git收录，已有本地文件保留。`runs/`仍使用原忽略规则；上述文件通过精确文件清单显式追踪，没有开放整个运行目录。后续新增结果仍须按相同范围筛选后显式加入Git。

结果分析见[EPRI服务器基线与方法二](../../docs/reports/method2-epri-no-good-server-baseline.md)、[方法一本机EPRI三类](../../docs/reports/method1-epri-no-good-local.md)及[绝缘子四类合并分析](../../docs/reports/method1-insulator-combined.md)。算法增益按各自同配置基线计算。
