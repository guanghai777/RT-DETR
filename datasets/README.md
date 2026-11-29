# 数据集说明

本目录不入库（`.gitignore` 已忽略），每个新服务器需要单独传输。

> 7 类数据集的 `insulator` 语义、XML/YOLO 标注不一致、类别混合粒度问题，
> 详细分析和修复方案见 [`docs/数据集问题与对齐方案.md`](../docs/数据集问题与对齐方案.md)。
>
> **重要**：7 类数据集的原始 YOLO 标签缺了 `broken_disc`（XML 中有 1,092 个对象），
> 原因是 XML 类名 `broken disc`（空格）没有映射到 YOLO 的 `broken_disc`（下划线）。
> 已生成修复版 `datasets/insulator-7cls-fixed`（见 1.1），训练请优先使用它。

## 数据集总览

| 项目内路径 | 实体位置 | 类别数 | 图像数 | 配置 |
| --- | --- | ---: | ---: | --- |
| `datasets/insulator` | `/home/pan/datasets/insulator`（软链接） | 7 | 2,828 | [`insulator.yaml`](../configs/datasets/insulator.yaml) |
| `datasets/insulator-7cls-fixed` | 项目内派生产物 | 7 | 2,828 | [`insulator-7cls-fixed.yaml`](../configs/datasets/insulator-7cls-fixed.yaml) |
| `datasets/insulator-5cls-fixed` | 项目内派生产物 | 5 | 2,175 | [`insulator-5cls-fixed.yaml`](../configs/datasets/insulator-5cls-fixed.yaml) |
| `datasets/power-defects-9cls` | `/home/pan/datasets/power-defects-9cls`（软链接） | 9 | 7,972 | [`power-defects-9cls.yaml`](../configs/datasets/power-defects-9cls.yaml) |
| `datasets/EPRI_v11` | 项目内真实目录 | 4 | 488 | [`EPRI_v11.yaml`](../configs/datasets/EPRI_v11.yaml) |
| `datasets/IDID_v6i` | 项目内真实目录 | 5 | 4,604 | [`IDID_v6i.yaml`](../configs/datasets/IDID_v6i.yaml) |

---

## 1. 绝缘子数据集（7 类）

```
datasets/insulator/
├── images/
│   ├── train/     # 2150 张
│   ├── val/       # 391 张（data.yaml 中映射为 test）
│   └── test/      # 287 张（data.yaml 中映射为 val）
└── labels/
    ├── train/
    ├── val/
    └── test/
```

配置见 [`configs/datasets/insulator.yaml`](../configs/datasets/insulator.yaml)。

> 注意：split 映射沿用原始项目：`test -> images/val`、`val -> images/test`。

标注格式：

- `labels/**/*.xml`：Pascal VOC，bbox + 可选 polygon；
- `labels/**/*.txt`：YOLO 5 列矩形；
- 1,391 个对象（`110_two_hight_glass` / `Glass_Dirty` / `Glass_Loss` / `Polyme_Dirty`）有 polygon；
- `insulator` / `pollution-flashover` / `broken disc` 只有 bbox；
- **当前 YOLO txt 缺 `broken_disc` 1,092 个**，需要从 XML 重新生成。

来源：Roboflow Insulator Faults Detection
<https://universe.roboflow.com/project-vmgqx/insulator-faults-detection>

### 1.1 修复后的 7 类数据集（推荐训练用）

由 [`scripts/repair_insulator_labels.py`](../scripts/repair_insulator_labels.py) 从 XML 重新生成：

```bash
python scripts/repair_insulator_labels.py --apply
```

- 输出：`datasets/insulator-7cls-fixed/`
- 配置：[`configs/datasets/insulator-7cls-fixed.yaml`](../configs/datasets/insulator-7cls-fixed.yaml)
- 规模：2,828 张图 / 6,761 个对象；
- `broken_disc`：1,092 个（已恢复）；
- 越界框：665 个 1 px 越界，已 clamp；
- 非法标签行：0；图像/标签配对完整；
- 未添加 `insulator` 父框，父框对齐方案见文档第 8.1 节。

### 1.2 修复后的 5 类派生数据集

在 7 类修复版基础上，去掉 `110_two_hight_glass` 和 `Polyme_Dirty`：

```bash
python scripts/repair_insulator_labels.py --classes 5 --apply
```

- 输出：`datasets/insulator-5cls-fixed/`
- 配置：[`configs/datasets/insulator-5cls-fixed.yaml`](../configs/datasets/insulator-5cls-fixed.yaml)
- 规模：2,175 张图 / 6,042 个对象；
- 类别：`insulator`、`broken_disc`、`Glass_Dirty`、`Glass_Loss`、`pollution-flashover`；
- 丢弃：只含 `110_two_hight_glass` / `Polyme_Dirty` 的 653 张图整体丢弃；
- split：train 1,704 / val 251 / test 220；
- 未添加 `insulator` 父框。

---

## 2. 电力缺陷数据集（9 类）

```
datasets/power-defects-9cls/
├── images/{train,val,test}/   # 5543 / 1595 / 834
├── labels/{train,val,test}/
├── classes.txt
└── data.yaml
```

配置见 [`configs/datasets/power-defects-9cls.yaml`](../configs/datasets/power-defects-9cls.yaml)。

split 直接对应 `images/{train,val,test}`，没有反向映射。类别：

`insulator`、`insulator_stringdrop`、`insulator_breakage`、`insulator_flashover`、
`damper`、`damper_defect`、`nest`、`junyahuan`、`junyahuanqingxie`

---

## 3. EPRI Insulator Defect 数据集（4 类，`EPRI_v11`）

来源：Roboflow `academic-it/epri-insulators` v11
<https://universe.roboflow.com/academic-it/epri-insulators/dataset/11>

- 许可：CC BY 4.0；引用 EPRI / Dexter Lewis / Pratik Kulkarni；
- 规模：488 张原图；train 300 / valid 100 / test 88；
- 实例：5,912（train 3,211 / valid 1,517 / test 1,184）；
- 图像：原始高分辨率（4512×3008、6000×4000 等），不是 640 方图；
- 类别：`broken`、`flash`、`good`、`string`；
- 类别分布：`good` 71.9%、`flash` 12.4%、`string` 9.5%、`broken` 6.2%；
- 与 `Downloads/2025155361.pdf`（Florence-VL 论文）的数据划分和类别分布完全一致。

配置见 [`configs/datasets/EPRI_v11.yaml`](../configs/datasets/EPRI_v11.yaml)。

> 目录下的 `data.yaml` 原为 `../train/images`，已改为 `train/images`，否则会解析到
> `datasets/train/images`（不存在）。

---

## 4. IDID 数据集（5 类，`IDID_v6i`）

来源：Roboflow `project-82gog/idid-99lkk` v6
<https://universe.roboflow.com/project-82gog/idid-99lkk/dataset/6>

- 许可：CC BY 4.0；
- 规模：4,604 张 640×640 图；train 4,318 / valid 244 / test 42；
- 实例：24,853（train 24,023 / valid 748 / test 82）；
- 类别：`damage`、`explosion`、`flashover`、`insulator`、`other`；
- 类别分布：`insulator` 47.2%、`flashover` 30.7%、`damage` 16.3%、`other` 3.2%、`explosion` 2.6%；
- Roboflow 记录每个源图生成了 **2 个增强版本**（随机裁剪/旋转/亮度等），
  因此 train/valid/test 之间可能存在同源图像，评估时要注意泄漏风险。

配置见 [`configs/datasets/IDID_v6i.yaml`](../configs/datasets/IDID_v6i.yaml)。

> 目录下的 `data.yaml` 原为 `../train/images`，已改为 `train/images`。

---

## 本地开发

- 7 类和 9 类数据集的实体放在 `/home/pan/datasets/`，通过软链接访问；
- `EPRI_v11` 和 `IDID_v6i` 是项目内真实目录，直接放在 `datasets/` 下；
- `datasets/` 下还保留了两个 Roboflow 原始 zip：
  - `EPRI Insulators.v11-original-resolution-transformer.yolov8.zip`（423M）
  - `IDID-----.v6i.yolov8.zip`（312M）
  确认解压数据可用后可以删除，不影响训练。

```bash
datasets/insulator          -> /home/pan/datasets/insulator
datasets/power-defects-9cls -> /home/pan/datasets/power-defects-9cls
datasets/EPRI_v11           # 真实目录
datasets/IDID_v6i           # 真实目录
```

新服务器上请把真实目录拷贝到 `datasets/` 下，或重建同样的软链接。
