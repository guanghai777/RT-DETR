# 工程目录与命名规范

自 2026-12-12 起，新建文件遵循本规范。现有训练产物保留原名及其元数据引用；不要为了改名破坏续训、归档校验或运行中的队列。

Agent 执行命令、后台任务和协作的规则统一维护在根目录 [AGENTS.md](../../AGENTS.md)，本文件负责目录与命名。

## 文件放置

| 内容 | 唯一用途与位置 |
| --- | --- |
| 项目入口 | 根目录 README，维护项目简介、文档导航与主要目录结构 |
| 部署、操作说明 | `docs/guides/<topic>.md` |
| 现行实验方案 | `docs/plans/<method>-<dataset>.md` |
| 实验结果分析 | `docs/reports/<method>-<dataset>-<scope>.md` |
| 通用说明与工程规则 | `docs/reference/<topic>.md` |
| 不再执行的方案、阶段快照、旧材料 | `docs/archive/`，注明原因和替代入口 |
| 数据质量报告与轻量证据 | `docs/dataset-audit/` |
| 报告插图 | `docs/assets/<topic>/`；新图不直接散放 assets 根目录 |
| 模型与实验清单 | `configs/experiments/<method>-<dataset>/` |
| 训练参数、原始指标、必要曲线 | `runs/train/<run-name>/` |
| 评价图表和原生输出 | `runs/val/<run-name>-<checkpoint>-<split>/` |
| stdout/stderr、命令、队列状态 | `runs/logs/<queue-name>/` |
| 权重本地归档 | `weights/<dataset>/<run-name>/`，同时记录 SHA256 |
| 大体量数据审计输出 | `runs/dataset-audit/<dataset>-<date>/` |
| 源码审计证据与工具 | `audit/`；由 docs 索引，不再复制一份报告 |

历史 `runs/analysis/`、`runs/server-check/` 等目录保留为已有引用入口。新实验的参数和指标按上表归到训练目录；预检 JSON 可以沿用现行 M2 工具要求的 `runs/server-check/`，其控制台日志仍应进入 `runs/logs/`。

## 实验与运行命名

区分实验 ID（结构或算法组）和运行名（某数据集、训练配置与机器上的一次运行）。正式实验 ID 必须先登记在对应的 `configs/experiments/<method>-<dataset>/experiments.yaml`（已授权 S4/S5 使用同目录独立 `experiments-s4-s5.yaml`），不能仅靠临时目录名定义一组新实验。

| 对象 | 规则 | 示例 |
| --- | --- | --- |
| 方法一实验 ID | 现有三位消融编码，保持各位含义 | `M1-000` 基线、`M1-100` C2f_LGLB、`M1-010` RFPN、`M1-001` LRSA、`M1-111` 完整方法 |
| 方法二实验 ID | 冻结的三组主体编号 | `M2-S1`、`M2-S2`、`M2-S3`；四类绝缘子补充清单登记 `M2-S4`、`M2-S5`，不使用旧 M2-001～005 |
| 数据集 ID | 数据配置 YAML 文件名去掉 `.yaml`，保留大小写与下划线 | `EPRI_v11_mirror4_no_good` |
| 运行位置 | 本机 `local`；服务器 `server` 或登记好的 `server<N>` | `server`、`server2`；实际主机另记元数据 |
| 报告显示名 | 本机统一追加 `-local`，其他机器明确位置 | `M1-000-local`、`M1-111-server2` |

新正式运行名统一为：

```text
<实验ID>-<数据集ID>-b<训练batch>[-img<输入尺寸>][-s<随机种子>][-r<YYYYMMDD-HHMMSS>]-<运行位置>
```

方括号表示可选字段，不写入实际名称。`imgsz=640` 和 `seed=0` 是命名的默认值，省略这两个标签；非默认值必须写入，顺序固定为 `img`、`s`、`r`、位置。完整参数仍以 args.yaml 和实验清单为准，不能从名称推断其他超参数。`b` 始终表示训练 batch；改变评价 batch 不更改训练运行名。

示例：

- `M1-000-EPRI_v11_mirror4_no_good-b4-local`
- `M2-S1-EPRI_v11_mirror4_no_good-b16-server`
- `M1-000-EPRI_v11_mirror4_no_good-b4-img512-s1-local`
- `M1-000-EPRI_v11_mirror4_no_good-b4-r20261212-203000-local`

最后一个示例只说明已获授权的独立重复运行如何命名，不构成额外训练授权。M2 仍每组只做一次正式训练，且保持冻结的输入尺寸与 seed。新 seed 属于独立运行；中断续训保持原运行身份，不通过改名冒充新实验。若框架把续训输出落到新目录，状态与归档中明确记录原运行及实际目录。

### 配套产物与队列

| 产物 | 格式 |
| --- | --- |
| 训练目录 | `runs/train/<run-name>/` |
| 独立评价目录 | `runs/val/<run-name>-<checkpoint>-<split>/` |
| 权重归档目录 | `weights/<dataset-id>/<run-name>/` |
| 新日志队列目录 | `runs/logs/<method>-<dataset-id>-b<batch>[-img<imgsz>][-s<seed>]-<location>-<YYYYMMDD-HHMMSS>/` |
| 每组训练/评价日志 | `<实验ID>-train.log`、`<实验ID>-val.log`、`<实验ID>-test.log` |

`checkpoint` 使用 `best`、`last` 或现有权重文件的 `epoch<N>` 主名，`split` 只使用 `val` 或 `test`。例如 `M2-S1-EPRI_v11_mirror4_no_good-b16-server-best-test`。阶段权重以实际完成轮次计数，沿用实验方案已冻结的 `epoch20.pt` 或历史 `epoch020.pt` 格式，不为补零改写已有归档。

队列的 method 统一 `method1`、`method2`；日期与重复运行标识均按 Asia/Shanghai。队列保存命令、status.json、各阶段日志，已有阶段 JSON 可作为命令记录，不重复维护第二份。非正式任务在完整运行名前加 `smoke-`、`probe-` 或 `dry-run-`，不能混入正式结果表。

### 脚本执行与历史兼容

新 Python 队列使用 `scripts/experiment_names.py` 的 `make_run_name()` 和 `make_evaluation_name()`，不要自行拼接字段。生成器校验名称字段格式；实验 ID 是否已登记、参数是否遵守冻结方案及输出是否重名，仍须由执行入口检查。只生成名称、不启动训练的命令：

```bash
python scripts/experiment_names.py --id M2-S1 \
  --dataset EPRI_v11_mirror4_no_good --batch 16 --location server
```

当前 EPRI 去 good 方法一和 M2 主队列已使用统一生成器，默认训练与评价名称保持兼容。既有队列路径（包括尚无时间戳或使用数据集简称的旧队列）继续沿用，不为命名调整重启、复制或迁移队列。

`train_local_series.py`、`run_local_followup.py` 及旧方法一 shell 脚本是绑定历史目录和评价工具的复现入口，旧 `local-M1-*`、仅 ID 等名称只允许用于其原任务；新实验不得复制这种命名。已完成结果保留原名，报告通过原始实验映射追溯。新名称发生冲突时直接停止，不自动加 `2`，也不使用 `exp`、`exp2`、`test1` 等无配置含义的正式名称。

## 其他文件命名

新文档使用英文小写加连字符，Python 脚本沿用下划线，文档标题可用中文。数据集和实验 ID 始终保持原始拼写，不另造 `no-gd`、`PD9` 等临时简称。已有冻结名称与历史证据保留。

## 日志与历史兼容

训练输出保留原生 Epoch、GPU_mem、损失表、验证表及 `[ETA]`；进度条原地刷新，每轮保留完整一块。要求每轮打印一次时：

```bash
python scripts/view_epoch_log.py <原始日志或队列status.json> --last 5 --follow
```

历史散落日志迁往 `runs/logs/legacy/<原runs相对路径>`，旧位置保留相对符号链接。内容逐文件核验 SHA256，清单保存在 `runs/logs/organization-manifest.json`。工具会跳过本机进程正在打开的日志；待相关进程结束后再执行：

```bash
python scripts/organize_logs.py          # 预览
python scripts/organize_logs.py --apply  # 迁移并保留兼容链接
```

兼容链接是历史引用入口，真实日志文件集中存放。运行中的方法二队列、同步脚本及训练权重不参与本次改名。

## 文档去重与实验口径

每个主题只维护一份现行主文档，其他位置链接过去；删除仅有跳转内容的重复文件，更新引用并登记迁移表。旧方案退出主导航并放入 archive，标明时间、失效原因和替代入口；包含独有结果和审计证据的记录按其数据集及时间保留。

报告中的 val（选权重）与 test（最终评价）分表、分 CSV。同数据集的服务器和本机结果合并分析，注明运行位置和训练 batch；增益对各自同配置基线计算。正常训练后使用该组 best.pt、同数据配置和输入尺寸评价 test，保存命令、日志、指标与图表。后续训练按实际完成轮次保留检查点与指标：140轮及以前每20轮，140轮后每5轮；220轮共23份阶段权重，另保留best/last，关键权重本地归档并核验 SHA256；未保存的历史权重如实注明缺失。历史已明确取消阶段归档的特定队列保留当时事实。
