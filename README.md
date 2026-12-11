# 绝缘子 / 电力缺陷检测 · RT-DETR 改进工程

阅读实验结果前，可先看[实验指标与训练参数说明](docs/实验指标与训练参数说明.md)，了解P/R/F1、mAP、参数量、FPS、batch、随机采样和best/last的含义。

方法二（M2）的实验编号、四种 Neck 路线、150 轮筛选与续训方案见[方法2-实验方案](docs/方法2-实验方案.md)。正式实验在服务器运行，第一阶段所有候选在各自 150 轮安全暂停后立即自动评价 best.pt 的 test；晋级模型续训结束后再次自动评价，不等后期补测。其中 M2-000 为 RT-DETR-R18 基准，M2-005 为方法一完整结构参照，须核验同配置服务器结果后复用或重跑。

基于 ultralytics 8.0.201 魔改框架的 RT-DETR 改进项目。**正式实验**使用两套数据集：

- **任务**：目标检测
  - 第一数据集 `power-defects-9cls`：9 类电力缺陷；
  - 第二数据集 `EPRI_v11_mirror4`：4 类绝缘子状态/缺陷。
- **正式实验数据集**：
  - **第一数据集**：`power-defects-9cls`（9 类，7,972 张，3.4G），沿用原始版本，
    用于 0718 论文复现；
  - **第二数据集**：`EPRI_v11_mirror4`（4 类，train 1,200 / valid 100 / test 88），
    train 为 300 张原图 × 4（原图 + h/v/d 镜像），配置见
    [`configs/datasets/EPRI_v11_mirror4.yaml`](configs/datasets/EPRI_v11_mirror4.yaml)；
  - 其他数据集（insulator 系列、EPRI_v11 原始版、IDID_V1.2、IDID_v6i）
    **暂不用于正式实验**。
- **数据来源**：`power-defects-9cls` 为 9 类电力缺陷数据集；
  `EPRI_v11_mirror4` 由 Roboflow EPRI Insulators v11 派生（CC BY 4.0）；
  其余数据集与镜像/泄漏分析见 [`datasets/README.md`](datasets/README.md)
- **正式实验模型配置**（4 类 / 9 类必须与数据 nc 一致）：
  - EPRI 四分类：`configs/experiments/method1-epri/models/`
    （基线 `M1-000-rtdetr-r18.yaml`、完整方法1 `M1-111-full.yaml`，以及 3 个单模块组）；
  - power-defects 九分类：配置保留在 `configs/experiments/method1-power-defects/`，
    但**当前实验暂停**（数据集暂未上传，暂不参与训练）。
  - **注意**：`ultralytics/cfg/models/rt-detr/rtdetr-r18.yaml` 和
    `improve/improve-method1.yaml` 仍是 7 类基配置，不能直接用于 4/9 类正式实验；
    `train.py` 会在启动前检查 model 与 data 的 `nc`，不一致直接报错。
- **方法1（0718 论文，已发表）**：`ultralytics/cfg/models/rt-detr/improve/improve-method1.yaml`
  （C2f_LGLB + TransformerEncoderLayer_LRSA + SNI + RepC3 + GSConvE）
- **当前方法**：`improve/improve.yaml`（C2f_LSBlock + DPB + MFM + MANet）
- **旧 7 类绝缘子数据**：仅作历史对照，不是正式实验数据集；原始 YOLO 标签缺
  `broken_disc`，修复版/派生版说明见
  [`docs/数据集问题与对齐方案.md`](docs/数据集问题与对齐方案.md)。

## 目录结构

```
rtdetr-improve/
├── train.py / val.py / detect.py / export.py   # 入口脚本
├── project_paths.py                            # 统一路径定义（换服务器无需改代码）
├── configs/
│   ├── datasets/
│   │   ├── power-defects-9cls.yaml             # ★ 正式数据集1：9 类
│   │   ├── EPRI_v11_mirror4.yaml               # ★ 正式数据集2：4 类镜像版
│   │   ├── EPRI_v11_mirror4_no_good.yaml       # EPRI 镜像版删除 good 的 3 类派生版
│   │   ├── insulator.yaml                      # 旧 7 类绝缘子配置（非正式实验）
│   │   ├── insulator-7cls-fixed.yaml           # 旧 7 类修复版
│   │   ├── insulator-5cls-fixed.yaml           # 旧 5 类派生版
│   │   ├── EPRI_v11.yaml                       # EPRI 原始版
│   │   ├── IDID_v6i.yaml                       # IDID 5 类
│   │   └── IDID_v6i_no_other.yaml              # IDID 删除 other 的 4 类派生版
│   └── experiments/
│       ├── server.env                          # ★ 最终 BATCH=16/WORKERS=4（EPRI 5 组统一；PD9 暂停）
│       ├── server_check.sh                     # ★ 服务器训练前检查/显存扫描/冒烟
│       ├── method1-epri/                       # ★ EPRI 四分类：5 组模型 + 清单 + 脚本
│       └── method1-power-defects/              # ★ power-defects 九分类：基线/完整方法1 + 脚本
├── ultralytics/
│   └── cfg/models/                             # ★ 改进模型 yaml（入库）
│       ├── rt-detr/improve/                    #   本项目的改进配置
│       ├── rt-detr/                            #   模块组合对照 yaml
│       └── yolo-detr/
├── tools/                                      # 分析脚本（FPS、热力图、ERF、COCO 指标…）
├── scripts/
│   ├── setup_env.sh                            # 一键安装依赖
│   ├── check_env.py                            # ★ 部署/训练前自检（可指定 model/data）
│   ├── check_formal_models.py                  # ★ EPRI 5 组加载/640 forward+backward/显存扫描（--ids all 含 PD9）
│   ├── check_experiment_configs.py             # ★ 清单 vs train.py/default.yaml 参数核对
│   ├── check_method1_epri.py                   # EPRI 5 组模型构建/显存检查
│   ├── repair_insulator_labels.py              # 旧 7 类标签修复
│   ├── audit_dataset.py                        # 数据集只读审计
│   ├── analyze_duplicate_report.py             # 重复对/簇分析
│   ├── analyze_dataset_audit.py                # 类别/尺度/特征层图表
│   └── analyze_parent_child.py                 # 父子框关系统计
├── docs/
│   ├── 部署指南.md                              # ★ 新服务器快速部署
│   ├── 方法1-数据集2实验计划.md                  # ★ EPRI 四分类实验方案与验收
│   ├── improve模型分析.md                        # ★ improve.yaml 结构、指标与已知问题
│   ├── 消融实验计划.md                          # 三因素消融分组与固定超参
│   ├── 数据集问题与对齐方案.md                  # 数据集语义差异与派生方案
│   ├── 数据集质量审查报告.md                    # 数据集质量、重复、尺度与标注审查
│   ├── dataset-audit/                           # 轻量统计结果与复现说明
│   └── LOSS改进系列.md
├── datasets/                                   # 数据集（不入库）
├── weights/                                    # 权重（不入库）
└── runs/                                       # 训练/验证输出（不入库）
```

## 版本管理说明

**入库**：全部脚本、`configs/`（含 `configs/experiments/`）、`docs/`、
`ultralytics/cfg/models/`（所有改进与对照 yaml）。

**不入库**（`.gitignore`）：

| 内容 | 原因 | 如何获取 |
| --- | --- | --- |
| `ultralytics/` 框架源码（除 `cfg/models`） | 22M 魔改框架，随环境部署 | [部署指南 · 第 2 步](docs/部署指南.md) |
| `datasets/` | power-defects 约 3.4G + EPRI mirror4 约 1.5G，含第三方数据授权 | [部署指南 · 第 4 步](docs/部署指南.md) |
| `weights/` `*.pt` `*.onnx` | 大文件 | [weights/README.md](weights/README.md) |
| `runs/` | 训练产物 | 本地训练生成 |

> 注意：`ultralytics/nn/` 里的自定义模块实现来自原始魔改框架，不在本仓库版本控制范围内。
> 新机器上必须先把完整框架拷贝到项目根目录，否则模型无法构建。

## 快速开始（框架与数据已就绪的机器）

当前正式范围是 **EPRI 5 组**；power-defects-9cls 实验暂停（数据集暂未上传）。
最终统一值：**batch=16、workers=4**（AuToDL_3 实测：batch=32 时 3 组 OOM，
batch=24 冒烟峰值 23.6G/24.5G 余量过小），已写入
[`configs/experiments/server.env`](configs/experiments/server.env)。

```bash
# 0) EPRI 数据集 + 模型 + 640 forward 自检
python scripts/check_env.py --forward --deep

# 0b) EPRI 五组加载/nc + batch=16/workers=4 显存检查 + 五组 1 epoch 冒烟
bash configs/experiments/server_check.sh
# 全部通过 -> 确认 16/4 可用；若失败，脚本会扫描 8/4 作为备用。
# PD9 数据上传后，可加 --with-pd9 恢复七组检查。

# 只做显存检查、不冒烟：
# bash configs/experiments/server_check.sh --no-smoke

# 1) 训练前 dry-run（只检查 model/data/nc/构建）
python train.py --formal --dry-run \
  --model configs/experiments/method1-epri/models/M1-111-full.yaml \
  --data  configs/datasets/EPRI_v11_mirror4.yaml \
  --batch <B> --workers <W>

# 2) 正式训练（--formal 固定超参；batch/workers 全组统一）
bash configs/experiments/method1-epri/train_all.sh
bash configs/experiments/method1-power-defects/train_all.sh

# 单组示例
python train.py --formal \
  --model configs/experiments/method1-epri/models/M1-111-full.yaml \
  --data  configs/datasets/EPRI_v11_mirror4.yaml \
  --batch <B> --workers <W> --device 0 --name M1-111

# 3) 验证（test split；val.py 会检查权重/数据类别是否一致）
python val.py --weights runs/train/M1-111/weights/best.pt \
  --data configs/datasets/EPRI_v11_mirror4.yaml \
  --split test --batch <B> --workers <W> --name M1-111

# 4) 推理
python detect.py --weights runs/train/M1-111/weights/best.pt \
  --source datasets/EPRI_v11_mirror4/test/images --name M1-111
```

批量脚本会优先读环境变量，其次读 `configs/experiments/server.env`；两者都没有 `BATCH/WORKERS`
时直接报错，不会偷偷使用某个默认 batch。`--formal` 固定 epochs/lr/weight_decay/warmup/LR 调度等，
但要求显式 `--model/--data/--batch/--workers`，batch 不再硬编码。

更多参数：

```bash
python train.py --help
python train.py --model <model.yaml> --data <data.yaml> --name exp_other
```

### 训练记录与续训

- 每次训练输出到 `runs/train/<name>/`：
  `args.yaml`（完整参数）、`results.csv`（逐 epoch 指标）、`results.png`、
  `confusion_matrix.png`、`train_batch*.jpg` / `val_batch*.jpg`、`weights/last.pt`、`weights/best.pt`。
- 批量脚本额外把 stdout 写到 `runs/logs/<id>-<时间>.log`。
- 中断续训（只对**正常保存、尚未结束**的 `last.pt` 有效）：

  ```bash
  python train.py --resume runs/train/<name>/weights/last.pt --batch <B> --workers <W> --device 0
  ```

  Ultralytics 会从 checkpoint 恢复模型、优化器、EMA 和 epoch；`--batch/--imgsz` 可在续训时覆盖。
  正常训练结束后 `final_eval` 会剥离优化器并把 `epoch` 标为 -1，此时 `best.pt/last.pt`
  不能用于续训，只能用于验证/推理。
- 本框架版本续训时，如果原 `runs/train/<name>` 仍存在，`increment_path` 会自动新建
  `runs/train/<name>2`。可先把原目录改名（如 `<name>_interrupted`）再续训，让新输出沿用原名字；
  或直接使用新目录里的 `last.pt/best.pt`。续训以 checkpoint 内的 `train_args` 为准。
- 训练前必须保证模型 yaml 的 `nc` 与数据 yaml 的 `nc` 一致；
  `train.py` 会在启动前检查并直接报错。

## 部署到新服务器

见 **[docs/部署指南.md](docs/部署指南.md)**，包含框架/数据集传输命令、环境安装、
CUDA 扩展、自检清单与常见问题。

## 数据与权重

- 数据集结构与来源：[datasets/README.md](datasets/README.md)
- 预训练权重下载：[weights/README.md](weights/README.md)
- split 映射以传入的 data yaml 为准：
  - `power-defects-9cls`：正常映射，`train/val/test -> images/{train,val,test}`；
  - `EPRI_v11_mirror4`：正常映射，`val -> valid/images`、`test -> test/images`；
  - 旧 `insulator.yaml`：`val -> images/test`、`test -> images/val`（仅历史对照，不是正式实验口径）。
  - 所有正式命令都必须显式传 `--data`，不要混用不同数据集的 `val`/`test` 数字。

## 工具脚本

| 脚本 | 用途 |
| --- | --- |
| `scripts/check_env.py` | 依赖/CUDA/数据/模型 nc/640 forward 自检（可指定 model/data） |
| `scripts/check_formal_models.py` | EPRI 5 组（可选 PD9）加载、nc、640 forward+backward、候选 batch 显存扫描 |
| `scripts/check_experiment_configs.py` | experiments.yaml 与 train.py/default.yaml 参数一致性核对 |
| `scripts/check_method1_epri.py` | EPRI 5 组模型 Params/GFLOPs/显存检查 |
| `val.py`（根目录） | 验证 + 论文指标表 |
| `tools/get_FPS.py` | 测推理 FPS / 延迟 |
| `tools/get_model_erf.py` | 有效感受野 ERF |
| `tools/heatmap.py` | Grad-CAM 系列热力图（需 `requirements-tools.txt`） |
| `tools/get_COCO_metrice.py` | COCO 指标（pycocotools + TIDE） |
| `tools/get_all_yaml_param_and_flops.py` | 批量统计各 yaml 的参数量 / FLOPs |
| `tools/main_profile.py` | 模型结构 profile |
| `tools/plot_result.py` | 多条训练曲线对比 |
| `tools/voc-yolo.py` | VOC XML → YOLO txt |
| `tools/test_env.py` | CUDA 扩展安装自检 |

## 致谢

- [Ultralytics](https://github.com/ultralytics/ultralytics)（AGPL-3.0）
- 原始 RT-DETR 改进框架与教程
- 数据集：Roboflow *Insulator Faults Detection*
