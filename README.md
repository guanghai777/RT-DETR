# 绝缘子缺陷检测 · RT-DETR 改进工程

基于 ultralytics 8.0.201 魔改框架的 RT-DETR 改进项目，面向绝缘子 7 类缺陷检测。

- **任务**：目标检测（7 类：`insulator`、`110_two_hight_glass`、`broken_disc`、
  `Glass_Dirty`、`Glass_Loss`、`pollution-flashover`、`Polyme_Dirty`）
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
- **注意**：原始 YOLO 标签缺 `broken_disc`（XML 中有 1,092 个对象）；
  已生成修复版 `datasets/insulator-7cls-fixed` 和 5 类派生版
  `datasets/insulator-5cls-fixed`，训练请分别使用
  [`configs/datasets/insulator-7cls-fixed.yaml`](configs/datasets/insulator-7cls-fixed.yaml)、
  [`configs/datasets/insulator-5cls-fixed.yaml`](configs/datasets/insulator-5cls-fixed.yaml)，
  说明见 [`docs/数据集问题与对齐方案.md`](docs/数据集问题与对齐方案.md)
- **默认模型 / 方法1（0718 论文，已发表）**：`ultralytics/cfg/models/rt-detr/improve/improve-method1.yaml`
  （C2f_LGLB + TransformerEncoderLayer_LRSA + SNI + RepC3 + GSConvE）
- **当前方法**：`improve/improve.yaml`（C2f_LSBlock + DPB + MFM + MANet）

## 目录结构

```
rtdetr-improve/
├── train.py / val.py / detect.py / export.py   # 入口脚本
├── project_paths.py                            # 统一路径定义（换服务器无需改代码）
├── configs/
│   └── datasets/
│       ├── insulator.yaml                      # 7 类绝缘子原始标签配置（入库）
│       ├── insulator-7cls-fixed.yaml           # 修复 broken_disc 后的 7 类配置（入库）
│       ├── insulator-5cls-fixed.yaml           # 去掉 110_two_hight_glass/Polyme_Dirty 的 5 类配置（入库）
│       ├── power-defects-9cls.yaml             # 9 类电力缺陷数据集配置（入库）
│       ├── EPRI_v11.yaml                       # EPRI 4 类公开数据集配置（入库）
│       ├── EPRI_v11_mirror4.yaml               # EPRI v11 四倍镜像增强版配置（入库）
│       └── IDID_v6i.yaml                       # IDID 5 类公开数据集配置（入库）
├── ultralytics/
│   └── cfg/models/                             # ★ 改进模型 yaml（入库）
│       ├── rt-detr/improve/                    #   本项目的改进配置
│       ├── rt-detr/                            #   模块组合对照 yaml
│       └── yolo-detr/
├── tools/                                      # 分析脚本（FPS、热力图、ERF、COCO 指标…）
├── scripts/
│   ├── setup_env.sh                            # 一键安装依赖
│   ├── check_env.py                            # 部署自检
│   ├── repair_insulator_labels.py              # XML→YOLO 标签修复
│   ├── audit_dataset.py                        # 数据集只读审计
│   ├── analyze_duplicate_report.py             # 重复对/簇分析
│   ├── analyze_dataset_audit.py                # 类别/尺度/特征层图表
│   └── analyze_parent_child.py                 # 父子框关系统计
├── docs/
│   ├── 部署指南.md                              # ★ 新服务器快速部署
│   ├── improve模型分析.md                        # ★ improve.yaml 结构、指标与已知问题
│   ├── 消融实验计划.md                          # ★ 三因素消融分组与固定超参
│   ├── 数据集问题与对齐方案.md                  # ★ 7类/9类语义差异、6类派生方案
│   ├── 数据集质量审查报告.md                    # ★ 三数据集质量、重复、尺度与标注审查
│   ├── dataset-audit/                           # ★ 轻量统计结果与复现说明
│   └── LOSS改进系列.md
├── datasets/                                   # 数据集（不入库）
├── weights/                                    # 权重（不入库）
└── runs/                                       # 训练/验证输出（不入库）
```

## 版本管理说明

**入库**：全部脚本、`configs/`、`docs/`、`ultralytics/cfg/models/`（所有改进与对照 yaml）。

**不入库**（`.gitignore`）：

| 内容 | 原因 | 如何获取 |
| --- | --- | --- |
| `ultralytics/` 框架源码（除 `cfg/models`） | 22M 魔改框架，随环境部署 | [部署指南 · 第 2 步](docs/部署指南.md) |
| `datasets/` | 两个数据集约 3.6G，含第三方数据授权 | [部署指南 · 第 4 步](docs/部署指南.md) |
| `weights/` `*.pt` `*.onnx` | 大文件 | [weights/README.md](weights/README.md) |
| `runs/` | 训练产物 | 本地训练生成 |

> 注意：`ultralytics/nn/` 里的自定义模块实现来自原始魔改框架，不在本仓库版本控制范围内。
> 新机器上必须先把完整框架拷贝到项目根目录，否则模型无法构建。

## 快速开始（框架与数据已就绪的机器）

```bash
# 0) 自检
python scripts/check_env.py

# 1) 训练（默认 improve-method1.yaml）
python train.py

# 2) 验证并输出论文指标表（参数量 / GFLOPs / FPS / 各类 mAP）
python val.py

# 3) 推理
python detect.py --source datasets/insulator/images/test
```

更多参数：

```bash
python train.py --help
python train.py --model ultralytics/cfg/models/rt-detr/improve/improve.yaml --name exp_manet
```

## 部署到新服务器

见 **[docs/部署指南.md](docs/部署指南.md)**，包含框架/数据集传输命令、环境安装、
CUDA 扩展、自检清单与常见问题。

## 数据与权重

- 数据集结构与来源：[datasets/README.md](datasets/README.md)
- 预训练权重下载：[weights/README.md](weights/README.md)
- 注意：数据集中 `test` 映射到 `images/val`、`val` 映射到 `images/test`（沿用原项目，
  `configs/datasets/insulator.yaml` 内有说明）

## 工具脚本

| 脚本 | 用途 |
| --- | --- |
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
