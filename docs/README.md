# 文档导航

现行文档按用途分类。目录 README 只做导航和目录说明；实验结构、参数与执行步骤在对应方案中维护，指标在对应数据集报告中维护。历史材料见[归档说明](archive/README.md)。

| 分类 | 现行入口 | 范围 |
| --- | --- | --- |
| Agent 执行约定 | [AGENTS.md](../AGENTS.md) | 环境检查、命令记录、后台任务、协作与验证交付 |
| 工程规范 | [目录、命名与日志](reference/project-layout.md) | 新文件位置、实验命名和历史兼容规则 |
| 部署 | [部署指南](guides/deployment.md) | 从仓库源码恢复环境与数据 |
| 方法二 | [三组主体方案](plans/method2-epri-no-good.md) | 当前 M2-S1/S2/S3 唯一方案与执行流程 |
| 结果 | [EPRI 去 good 服务器基线与方法二](reports/method2-epri-no-good-server-baseline.md) | 最新同配置对照，服务器及本机增益分别计算 |
| 结果 | [方法二三组完成时分析](reports/method2-epri-no-good-analysis.md) | 逐类、收敛、本机对照与原始归档快照 |
| 结果 | [方法一 EPRI 去 good 本机五组](reports/method1-epri-no-good-local.md) | 三分类、batch=4、本机 |
| 结果 | [绝缘子四类合并分析](reports/method1-insulator-combined.md) | 同数据集服务器与本机、各自基线 |
| 结果 | [方法一 EPRI 四类与电力九类](reports/method1-epri4-power9.md) | 历史实验结果，不能混入三分类结果 |
| 指标说明 | [实验指标与训练参数](reference/metrics-and-training.md) | P/R/F1、mAP、日志、权重含义 |
| 数据审计 | [审查报告与证据索引](dataset-audit/README.md) | 数据版本、泄漏、标注复核与轻量统计 |
| 数据管理 | [数据集说明](../datasets/README.md) | 来源、派生、目录和授权 |
| 权重管理 | [权重说明](../weights/README.md) | 权重来源与归档 |
| 源码审计 | [源码审计报告](../audit/METHOD2_SOURCE_AUDIT.md) | 源码对象与来源证据；历史审计快照 |
| 整理记录 | [2026-12-12 整理记录](reference/organization-2026-12-12.md) | 归档原因、合并删除与路径映射 |

配置目录保留就近说明，负责本目录用途及指向主文档：

- [方法二三组配置](../configs/experiments/method2-epri-no-good/README.md)
- [方法一 EPRI 去 good 配置](../configs/experiments/method1-epri-no-good/README.md)
- [方法一 EPRI 四类历史配置](../configs/experiments/method1-epri/README.md)
- [方法一电力九类配置](../configs/experiments/method1-power-defects/README.md)

`assets/<主题>/` 保存报告图表，`dataset-audit/` 保存审计报告和证据。带日期的审计记录或实验快照描述当时的数据与环境，不能当作实时状态；实时进度读取 `runs/logs/<队列>/status.json`。
