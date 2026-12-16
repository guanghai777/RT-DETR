# 文档导航

现行文档按用途分类。目录 README 只做导航和目录说明；实验结构、参数与执行步骤在对应方案中维护，指标在对应数据集报告中维护。历史材料见[归档说明](archive/README.md)。

| 分类 | 现行入口 | 范围 |
| --- | --- | --- |
| Agent 执行约定 | [AGENTS.md](../AGENTS.md) | 环境检查、命令记录、后台任务、协作与验证交付 |
| 工程规范 | [目录、命名与日志](reference/project-layout.md) | 新文件位置、实验命名和历史兼容规则 |
| 部署 | [部署指南](guides/deployment.md) | 从仓库源码恢复环境与数据 |
| 方法二 | [三组主体方案](plans/method2-epri-no-good.md) | 当前 M2-S1/S2/S3 唯一方案与执行流程 |
| 方法二 | [本机四类绝缘子运行方案](plans/method2-insulator-4cls-no-glassdirty.md) | M2 S1/S2/S3 与后续 S4/S5 在 insulator-4cls-no-glassdirty 的本机预检与队列 |
| 结果 | [方法一 EPRI 去 good](reports/method1-epri-no-good-analysis.md) | 本机五组、last补评、服务器R18基线及缺陷逐类分析 |
| 结果 | [方法二 EPRI 去 good](reports/method2-epri-no-good-analysis.md) | 三组、同配置R18增益、逐类、收敛与归档 |
| 结果 | [绝缘子四类合并分析](reports/insulator-4cls-ng-combined.md) | 同数据集方法一服务器与本机、方法二 M2-S1 至 S5 本机、各自基线 |
| 结果 | [方法一 EPRI 四类与电力九类](reports/method1-epri4-power9.md) | 历史实验结果，不能混入三分类结果 |
| 指标说明 | [实验指标与训练参数](reference/metrics-and-training.md) | P/R/F1、mAP、日志、权重含义 |
| 数据审计 | [审查报告与证据索引](dataset-audit/README.md) | 数据版本、泄漏、标注复核与轻量统计 |
| 数据管理 | [数据集说明](../datasets/README.md) | 来源、派生、目录和授权 |
| 权重管理 | [权重说明](../weights/README.md) | 权重来源与归档 |
| 源码审计 | [源码审计报告](../audit/METHOD2_SOURCE_AUDIT.md) | 源码对象与来源证据；历史审计快照 |
| 整理记录 | [2026-12-12 整理记录](reference/organization-2026-12-12.md) | 归档原因、合并删除与路径映射 |

配置目录保留就近说明，负责本目录用途及指向主文档：

- [方法二三组配置](../configs/experiments/method2-epri-no-good/README.md)
- [方法二本机四类绝缘子配置](../configs/experiments/method2-insulator-4cls-no-glassdirty/README.md)
- [方法一 EPRI 去 good 配置](../configs/experiments/method1-epri-no-good/README.md)
- [方法一 EPRI 四类历史配置](../configs/experiments/method1-epri/README.md)
- [方法一电力九类配置](../configs/experiments/method1-power-defects/README.md)

`assets/<主题>/` 保存报告图表，`dataset-audit/` 保存审计报告和证据。带日期的审计记录或实验快照描述当时的数据与环境，不能当作实时状态；实时进度读取 `runs/logs/<队列>/status.json`。
