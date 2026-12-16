# 绝缘子 / 电力缺陷检测 · RT-DETR 改进工程

基于项目内的 Ultralytics 8.0.201 魔改框架。现行方法二采用 **M2-S1、M2-S2、M2-S3** 三组，数据集为 `EPRI_v11_mirror4_no_good`（broken / flash / string），每组一次 220 轮训练。结构和执行要求以[方法二方案](docs/plans/method2-epri-no-good.md)为准。

本分支另执行绝缘子四类 S4/S5：每组 220 轮，S3 完成后串行预检和训练，配置及操作见[本机方案](docs/plans/method2-insulator-4cls-no-glassdirty.md#4-s4s5-后续正式实验)。

从[文档导航](docs/README.md)查找说明；目录与命名遵循[工程规范](docs/reference/project-layout.md)。历史计划集中在 `docs/archive/`，不作为当前执行指令。实验实时进度读取各队列的 `status.json`。

| 要做的事 | 入口 |
| --- | --- |
| 部署环境 | [部署指南](docs/guides/deployment.md) |
| 查看当前 M2 方案与预检步骤 | [方法二方案](docs/plans/method2-epri-no-good.md) |
| 查看 M2 本机四类绝缘子运行方案 | [M2 本机方案](docs/plans/method2-insulator-4cls-no-glassdirty.md) |
| 查 EPRI 去 good 方法一结果 | [方法一：本机五组与服务器基线](docs/reports/method1-epri-no-good-analysis.md) |
| 查 EPRI 去 good 方法二结果 | [方法二：三组、服务器基线与详细分析](docs/reports/method2-epri-no-good-analysis.md) |
| 查绝缘子四类合并结果（含方法二 M2-S1 至 S5 本机） | [合并分析](docs/reports/insulator-4cls-ng-combined.md) |
| 查 EPRI 四类与电力九类方法一结果 | [结果报告](docs/reports/method1-epri4-power9.md) |
| 理解指标与训练日志 | [指标与参数说明](docs/reference/metrics-and-training.md) |
| 查数据来源、派生与质量风险 | [数据说明](datasets/README.md)、[审计入口](docs/dataset-audit/README.md) |

## 工程目录结构

以下列出主要目录和维护入口；数据文件、逐次运行产物与缓存不逐项展开。调整目录、关键文件或脚本入口时，须在同一次任务中同步更新本节及相关链接，具体要求见 [AGENTS.md](AGENTS.md)。

```text
rtdetr-improve/
├── README.md                                  # 项目入口、文档导航与目录结构
├── AGENTS.md                                  # Agent 执行、协作与实验约定
├── train.py / val.py / detect.py / export.py   # 训练、评价、推理、导出入口
├── project_paths.py                           # 公共路径
├── requirements.txt                           # 基础依赖
├── requirements-method2.txt                   # 方法二依赖说明与条件版本约束
├── requirements-tools.txt                     # 可选分析工具依赖
├── setup.py / setup.cfg                       # 框架安装与构建配置
├── configs/
│   ├── datasets/                              # 数据集 YAML
│   ├── experiments/
│   │   ├── server.env                         # 既有服务器 batch/workers/device 设置
│   │   ├── server_check.sh                    # 方法一服务器检查入口
│   │   ├── method1-epri/                      # 方法一 EPRI 四类历史配置与脚本
│   │   ├── method1-epri-no-good/              # 方法一 EPRI 三类配置与实验清单
│   │   ├── method1-power-defects/             # 方法一电力九类配置与脚本
│   │   ├── method2-epri-no-good/              # 当前 M2 三组模型、清单与局部 AGENTS.md
│   │   └── method2-insulator-4cls-no-glassdirty/ # M2 本机四类绝缘子模型与清单
│   └── xanylabeling/                          # 标注工具配置
├── ultralytics/                               # 已入库的魔改框架源码
│   ├── cfg/                                  # 模型 YAML 与框架默认配置
│   ├── engine/                               # 训练、评价与推理引擎
│   └── nn/                                   # Backbone、Encoder 等网络模块
├── scripts/                                   # 队列、评价、数据处理、审计与维护脚本
│   ├── run_epri_no_good_series.py             # 方法一 EPRI 三类本机队列
│   ├── epri_result_tables.py                  # 方法一总体、缺陷宏平均与逐类val/test表
│   ├── run_method2_series.py                  # 方法二三组服务器队列
│   ├── run_method2_local_series.py            # 方法二清单驱动本机队列（S1/S2/S3 或 S4/S5）
│   ├── run_method2_followup.py                # 等待既有队列后预检、训练 S4/S5 与生成对比
│   ├── check_method2_models.py                # 方法二模型与运行环境预检
│   ├── experiment_names.py                    # 统一生成运行名与评价名
│   ├── view_epoch_log.py                      # 每轮输出一个原生日志完整块
│   └── organize_logs.py                       # 历史日志迁移与兼容链接维护
├── tools/                                     # FPS、热力图、ERF、COCO 指标等分析工具
├── docs/
│   ├── README.md                             # 文档总导航
│   ├── guides/                               # 部署与操作说明
│   ├── plans/                                # 现行实验方案
│   ├── reports/                              # 按数据集和实验范围组织的结果报告
│   │   ├── method1-epri-no-good-analysis.md    # 方法一本机五组、服务器基线与缺陷逐类分析
│   │   ├── method2-epri-no-good-analysis.md    # 方法二三组及同配置基线对比
│   │   └── insulator-4cls-ng-combined.md       # 绝缘子四类方法一/方法二本机合并结果
│   ├── reference/                            # 工程规范、指标说明与整理记录
│   ├── dataset-audit/                        # 数据质量报告、轻量统计与复核证据
│   ├── assets/                               # 按报告主题归类的插图与导出表
│   └── archive/                              # 过期方案、阶段快照与历史材料
├── audit/                                     # 源码审计报告、清单、哈希与校验工具
├── datasets/                                  # 数据本体不入库；README.md 说明来源与派生
├── weights/                                   # 权重不入库；README.md 说明来源与归档
└── runs/                                      # 运行产物，不入库
    ├── train/<run-name>/                      # args.yaml、CSV、曲线与训练权重
    ├── val/<run-name>-<checkpoint>-<split>/   # val/test 独立评价输出
    ├── detect/                               # 推理可视化
    ├── logs/
    │   ├── <queue-name>/                      # 命令、原生日志、状态与归档记录
    │   └── legacy/                            # 已归位的历史日志；旧位置保留兼容链接
    ├── dataset-audit/                         # 数据审计的大体量输出
    ├── server-check/                          # 既有预检 JSON 等结果
    ├── local-check/                           # 本机 M2 预检 JSON
    └── analysis/                              # 历史分析入口，保留原始引用
```

源码、配置、脚本和文档纳入 Git；数据、权重、运行产物和缓存按 `.gitignore` 排除。新机器直接获取本仓库的框架源码；不要再用旧实例的框架覆盖它。权重来源见 [weights/README.md](weights/README.md)。

在已准备好的项目环境中，先做方法二预检（不会启动正式训练）：

```bash
python scripts/check_method2_models.py --batch 16 --device 0 \
  --json-out runs/server-check/method2-b16.json
python scripts/run_method2_series.py --dry-run
```

正式执行、训练后同权重的 val/test 评价、140轮及以前每20轮、之后每5轮的检查点及 SHA256 归档要求集中在[方法二方案](docs/plans/method2-epri-no-good.md)。方法一各数据集配置从[文档导航](docs/README.md)进入。

查看日志时，每轮输出一个原生完整块：

```bash
python scripts/view_epoch_log.py <原始日志或队列status.json> --last 5 --follow
```

框架许可沿用 Ultralytics AGPL-3.0；数据授权见[数据说明](datasets/README.md)。
