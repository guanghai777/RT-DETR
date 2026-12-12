# 数据集说明

本目录不入库（`.gitignore` 已忽略），每个新服务器需要单独传输。

> **正式实验数据集**：第一数据集 `power-defects-9cls`（沿用原始版本）；
> 第二数据集 `EPRI_v11_mirror4`（train 300 原图 ×4 = 1,200 张，见第 5 节）。
> 其他数据集暂不用于正式实验。

> 7 类数据集的 `insulator` 语义、XML/YOLO 标注不一致、类别混合粒度问题，
> 详细分析和修复方案见 [`docs/dataset-audit/insulator-label-alignment.md`](../docs/dataset-audit/insulator-label-alignment.md)。
>
> **重要**：7 类数据集的原始 YOLO 标签缺了 `broken_disc`（XML 中有 1,092 个对象），
> 原因是 XML 类名 `broken disc`（空格）没有映射到 YOLO 的 `broken_disc`（下划线）。
> 已生成修复版 `datasets/insulator-7cls-fixed`（见 1.1），训练请优先使用它。
>
> **重要（IDID）**：`IDID_V1.2` 的 1,600 张训练图不是 1,600 个独立场景，而是
> **400 个场景 × 4 份**（原图 + 水平/垂直/180° 镜像，见 4.1）。
> `IDID_v6i` 继承了这批镜像变体，其 valid 有 160 张图（133 个场景）与 train
> 同图，只有 82 张可作无泄漏验证集（见 4.2）。

## 数据集总览

| 项目内路径 | 实体位置 | 类别数 | 图像数 | 配置 |
| --- | --- | ---: | ---: | --- |
| `datasets/insulator` | `/home/pan/datasets/insulator`（软链接） | 7 | 2,828 | [`insulator.yaml`](../configs/datasets/insulator.yaml) |
| `datasets/insulator-7cls-fixed` | 项目内派生产物 | 7 | 2,828 | [`insulator-7cls-fixed.yaml`](../configs/datasets/insulator-7cls-fixed.yaml) |
| `datasets/insulator-5cls-fixed` | 项目内派生产物 | 5 | 2,175 | [`insulator-5cls-fixed.yaml`](../configs/datasets/insulator-5cls-fixed.yaml) |
| `datasets/insulator-4cls-fixed` | 项目内派生产物 | 4 | 2,030 | [`insulator-4cls-fixed.yaml`](../configs/datasets/insulator-4cls-fixed.yaml) |
| `datasets/insulator-4cls-no-glassdirty` | 项目内派生产物 | 4 | 1,743 | [`insulator-4cls-no-glassdirty.yaml`](../configs/datasets/insulator-4cls-no-glassdirty.yaml) |
| `datasets/power-defects-9cls` | `/home/pan/datasets/power-defects-9cls`（软链接） | 9 | 7,972 | [`power-defects-9cls.yaml`](../configs/datasets/power-defects-9cls.yaml) |
| `datasets/EPRI_v11` | 项目内真实目录 | 4 | 488 | [`EPRI_v11.yaml`](../configs/datasets/EPRI_v11.yaml) |
| `datasets/EPRI_v11_mirror4` | 项目内派生产物 | 4 | 1,388（train 1,200 / valid 100 / test 88） | [`EPRI_v11_mirror4.yaml`](../configs/datasets/EPRI_v11_mirror4.yaml) |
| `datasets/EPRI_v11_mirror4_no_good` | 项目内派生产物，删除 good 框 | 3 | 1,388（train 1,200 / valid 100 / test 88） | [`EPRI_v11_mirror4_no_good.yaml`](../configs/datasets/EPRI_v11_mirror4_no_good.yaml) |
| `datasets/IDID_V1.2` | 项目内真实目录 | 1（+3 种壳状态） | 1,600 训练 + 88 测试 | 原始 JSON，无 YOLO 配置 |
| `datasets/IDID_v6i` | 项目内真实目录 | 5 | 4,604 | [`IDID_v6i.yaml`](../configs/datasets/IDID_v6i.yaml) |
| `datasets/IDID_v6i_no_other` | 项目内派生产物，删除 other 框 | 4 | 4,604 | [`IDID_v6i_no_other.yaml`](../configs/datasets/IDID_v6i_no_other.yaml) |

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

### 1.3 修复后的 4 类派生数据集

在 5 类基础上去掉 `Glass_Loss`，由
[`scripts/make_insulator_4cls.py`](../scripts/make_insulator_4cls.py) 生成：

```bash
python scripts/make_insulator_4cls.py
```

- 输出：`datasets/insulator-4cls-fixed/`
- 配置：[`configs/datasets/insulator-4cls-fixed.yaml`](../configs/datasets/insulator-4cls-fixed.yaml)
- 规模：2,030 张图 / 5,871 个对象；
- 类别：`insulator`、`broken_disc`、`Glass_Dirty`、`pollution-flashover`；
- 重映射：原 `pollution-flashover` 4 → 3；
- 丢弃：只含 `Glass_Loss` 的 145 张图（train 101 / val 29 / test 15），
  没有图片同时含 `Glass_Loss` 和其它类；
- split：train 1,603 / val 222 / test 205；
- split 采用直观映射：`val -> images/val`、`test -> images/test`。

### 1.4 修复后的 4 类派生数据集（去掉 Glass_Dirty）

在 5 类基础上去掉 `Glass_Dirty`，保留 `Glass_Loss`，由
[`scripts/make_insulator_4cls.py`](../scripts/make_insulator_4cls.py) 生成：

```bash
python scripts/make_insulator_4cls.py --drop Glass_Dirty \
  --dst datasets/insulator-4cls-no-glassdirty --force
```

- 输出：`datasets/insulator-4cls-no-glassdirty/`
- 配置：[`configs/datasets/insulator-4cls-no-glassdirty.yaml`](../configs/datasets/insulator-4cls-no-glassdirty.yaml)
- 规模：1,743 张图 / 5,541 个对象；
- 类别：`insulator`、`broken_disc`、`Glass_Loss`、`pollution-flashover`；
- 重映射：原 `Glass_Loss` 3 → 2，`pollution-flashover` 4 → 3；
- 丢弃：只含 `Glass_Dirty` 的 432 张图（train 307 / val 79 / test 46），
  没有图片同时含 `Glass_Dirty` 和其它类；
- split：train 1,397 / val 172 / test 174；
- split 采用直观映射：`val -> images/val`、`test -> images/test`；
- 与 1.3 的区别：本数据集保留 `Glass_Loss`，1.3 去掉 `Glass_Loss`、保留 `Glass_Dirty`。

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

## 4. IDID 数据集

IDID（Insulator Defect Image Dataset）有两个版本目录：

- `datasets/IDID_V1.2`：EPRI 发布的原始高清版，带完整框标注（4.1）；
- `datasets/IDID_v6i`：Roboflow 上的 640×640 检测版，5 类 YOLO 标签（4.2）。

两者共享部分场景和 h/v/d 镜像关系，但文件组织、类别定义和 split 不同，
不要混在一起统计。

### 4.1 EPRI 原始版 `IDID_V1.2`

来源：EPRI, *Insulator Defect Image Dataset - Version 1.2: ReadMe*, 文档号
`3002017949`（2020）。目录内附两份官方 PDF（`ReadMe -V1.2 for IDID (1).pdf`、
`Train_IDID_V1.2/Train/3002017949 -V1.2 for IDID.pdf`）。

```
datasets/IDID_V1.2/
├── Train_IDID_V1.2/Train/
│   ├── Images/            # 1,600 张高清图（400 个场景 × 4 变体）
│   ├── labels_v1.2.json   # 1,600 条记录，18,912 个 insulator 框
│   └── 3002017949 -V1.2 for IDID.pdf
├── Test_IDID/Test/        # 88 张高清图，无标注
└── ReadMe -V1.2 for IDID (1).pdf
```

#### 命名规则（镜像扩展）

原始图像只有 **400 个场景**，EPRI 用镜像把每个场景扩成 4 张，命名后缀如下：

| 文件名 | 含义 | 框变换（像素坐标） |
| --- | --- | --- |
| `{编号}.JPG` | 原图 | — |
| `{编号}h.JPG` | 水平镜像（左右翻转） | `x' = W - x - w`，`y/w/h` 不变 |
| `{编号}v.JPG` | 垂直镜像（上下翻转） | `y' = H - y - h`，`x/w/h` 不变 |
| `{编号}d.JPG` | 180° 旋转（= h + v） | `x'`、`y'` 同时变换 |

- 编号是场景 ID，如 `000000795`、`170713`；扩展名混用 `.JPG` / `.jpg` / `.jpeg`，
  同一组内也可能不一致。
- 编号中的 `-`（如 `170513-2-`）是原文件名的一部分，不是变体后缀。
- 官方 ReadMe **没有**解释 h/v/d 的含义，上表由逐像素比对和标签几何验证得出：
  h 变体与原图的差异仅为 JPEG 重编码噪声（平均差 ≈ 0.17/255），v 变体上下翻转后
  平均差为 0，d 变体与 180° 旋转结果一致。

#### 规模与统计

- Train：400 个场景 × 4 变体 = **1,600 张**高清图，18,912 个目标框；
- 每个场景的 4 个变体齐全，且 4 份标签的框数量完全一致；
- `labels_v1.2.json` 覆盖全部 1,600 张，**每个镜像变体的框都已做对应变换**
  （个别差 1 px 是坐标取整），不是只标了原图；
- 所有目标 `name` 均为 `insulator`，`material` 均为 `porcelain`；
  细分靠 `conditions` 字段：
  - `No issues`：13,060（69.1%）
  - `glaze: Flashover damage`：2,564（13.6%）
  - `shell: Broken`：1,180（6.2%）
  - `notbroken-notflashed`：304（1.6%）
  - 其余 1,804 个对象没有 `conditions` 字段；
- 每张图 2–43 个框，平均 11.82 个；
- 图像为原始高分辨率（5520×3680、4416×3312、3680×2456 等），不是 640 方图。

> `Test_IDID/Test` 的 88 张图**没有标注**（JSON 只覆盖 train）。
> 其中 `170810.JPG` 与 train 的 `170810.JPG` 是同一张照片（像素一致，仅 JPEG
> 压缩质量不同），存在 1 张泄漏。

> **注意**：`1,600 张`不等于 1,600 个独立场景，实际只有 400 个。
> 训练时可以把它当作"内置翻转增强"使用，但论文/统计中应写成
> "400 个场景 + 3 倍镜像扩展"，不能声称有 1,600 张独立图像。

与 `IDID_v6i` 的关系：v6i 的 1,392/1,600 个变体文件名来自本目录（覆盖 348/400 个
场景）；v6i 另有约 897 个本目录没有的场景。

### 4.2 Roboflow 640 版 `IDID_v6i`（5 类）

来源：Roboflow `project-82gog/idid-99lkk` v6
<https://universe.roboflow.com/project-82gog/idid-99lkk/dataset/6>

- 许可：CC BY 4.0；
- 规模：4,604 张 640×640 图；train 4,318 / valid 244 / test 42；
- 实例：24,853（train 24,023 / valid 748 / test 82）；
- 类别：`damage`、`explosion`、`flashover`、`insulator`、`other`；
- 类别分布：`insulator` 47.2%、`flashover` 30.7%、`damage` 16.3%、`other` 3.2%、`explosion` 2.6%；
- 预处理：EXIF 自动转正 + stretch 到 640×640；train 对每个源图额外做了 1 次
  随机增强（裁剪 10–30%、旋转 ±15°、shear ±10°、亮度/曝光、模糊、椒盐噪声）。

#### 命名规则（Roboflow 导出）

```
{原文件名}_{原扩展名}.rf.{32 位 md5}.jpg
例：170713h_JPG.rf.dfd63a54048121f1e45671088049c031.jpg
        ^stem^   ^原扩展名 ^Roboflow 标记 ^上传版本哈希
```

- h/v/d 后缀保留在 stem 中，可以直接从文件名判断镜像关系，无需比较图像；
- 同一 stem 的两个哈希 = 原图与其拼接/遮挡版本（见下文）；
- 解析时应对 `_jpeg` / `_jpg` / `_JPG` / `_png` 做兼容。

#### 镜像变体与泄漏（重点）

- 4,604 张 = train 2,159 个 stem × 2 + valid 244 + test 42；
- 每个 stem 的 2 个文件 = 原图 + 预生成的拼接/遮挡（mosaic/occlusion）版本；
  一个完整场景（4 个镜像变体都在 train，共 267 个）在 train 中为 4 × 2 = 8 张，
  属于内置增强，不增加独立场景数；
- 去掉 stem 末尾的 `h`/`v`/`d` 后，全数据集只有 **1,245 个唯一场景**；
  train 的 2,159 个 stem 对应 1,119 个场景；
- **跨 split 同图泄漏已逐文件核对**：
  - valid 有 **160 张**（133 个场景）与 train 中的某张图是同一张照片的镜像，
    stretch 到 640 后相关系数 ≈ 1.000；例如 valid `000000795h` ↔ train `000000795d`；
  - 另有 **3 对同场景不同拍摄帧**（文件名不同）：valid `185` ↔ train `119`、
    valid `050` ↔ train `189`、test `221` ↔ train `206`；
  - valid 的 244 张中只有 **82 张**（82 个场景）与 train 无同场景图，可直接作为
    无泄漏验证集，清单见
    [`dataset-audit/IDID_v6i-valid-clean.txt`](../docs/dataset-audit/IDID_v6i-valid-clean.txt)；
  - test 的 42 张中只有 `221` 与 train `206` 同场景，其余 41 张相对干净；
  - 逐文件对照见
    [`dataset-audit/IDID_v6i-cross-split-duplicates.csv`](../docs/dataset-audit/IDID_v6i-cross-split-duplicates.csv)，
    完整分析见
    [`dataset-audit/IDID_v6i-split-leakage.md`](../docs/dataset-audit/IDID_v6i-split-leakage.md)。
- **直接在该 valid 上算 mAP 会偏乐观**，建议改用 82 张干净子集或按场景 ID 重划。

配置见 [`configs/datasets/IDID_v6i.yaml`](../configs/datasets/IDID_v6i.yaml)。

### 4.3 `IDID_v6i_no_other`（删除 other 的四类派生版）

2026-12-10 从本地 `IDID_v6i` 独立复制生成，原始数据集保留。
移除类别 ID 4 的全部 793 个框：train 763、valid 30、test 0。
原数据中没有仅含 other 的图片（138 张 train 和 4 张 valid 均混有其他类别），
因此没有删除图片。原有 train/valid/test 划分、图片文件名及类别 ID 0–3 保持不变。

| 划分 | 图片数 | 保留框数 |
| --- | ---: | ---: |
| train | 4,318 | 23,260 |
| valid | 244 | 718 |
| test | 42 | 82 |
| 合计 | 4,604 | 24,060 |

类别依次为 `damage`、`explosion`、`flashover`、`insulator`。
根目录包含 `data.yaml`、`classes.txt` 和 `DERIVATION.json`；上游 README 文本保留用于溯源，
其统计描述原始五类导出。图片为独立副本，已逐文件核对 SHA256。
本次仅筛除 other 标注，原始数据的镜像、拼接增强和跨 split 重复关系仍然存在。

复现脚本：[`scripts/create_idid_no_other.py`](../scripts/create_idid_no_other.py)。
运行日志：`runs/logs/IDID_v6i_no_other_creation-local.log`；
生成命令、逐文件清单及 SHA256、汇总统计保存在
`runs/train/IDID_v6i_no_other_creation-local/`。
训练配置：[`configs/datasets/IDID_v6i_no_other.yaml`](../configs/datasets/IDID_v6i_no_other.yaml)。

> 目录下的 `data.yaml` 原为 `../train/images`，已改为 `train/images`。

> 做对比实验时建议按"去掉 h/v/d 后缀的场景 ID"分组划分，
> 并让 val/test 每个场景只保留原图，否则 mAP 不可比。

---

## 5. EPRI_v11_mirror4（四倍镜像增强版）

由 `datasets/EPRI_v11` 派生，仅增强训练集：

```bash
python scripts/augment_epri_dataset.py --apply --allow-reviewed-overlap
```

- 输出：`datasets/EPRI_v11_mirror4/`
- 配置：[`configs/datasets/EPRI_v11_mirror4.yaml`](../configs/datasets/EPRI_v11_mirror4.yaml)
- 增强规则：train 每张原图保留，另生成 h（左右）、v（上下）、d（180°）三张镜像；
  valid/test 原样复制，不参与增强、不重新划分；
- 镜像图保存为 JPEG（quality 95、4:4:4）：
  `{原名}__mirror_{h,v,d}.jpg`，原图保持原文件名；
- 体积约 1.5G（900 张镜像）；此前无损 PNG 版约 6.1G，已弃用；
- 镜像标签按 `x' = 1-x`（h/d）、`y' = 1-y`（v/d）同步变换，`w/h` 不变；
- 原始分辨率不变；valid/test 的图像和标签与 `EPRI_v11` 逐字节一致。

| Split | 图像数 | 实例数 | broken | flash | good | string |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| train | 1,200 | 12,844 | 900 | 1,748 | 8,892 | 1,304 |
| valid | 100 | 1,517 | 70 | 204 | 1,118 | 125 |
| test | 88 | 1,184 | 69 | 95 | 911 | 109 |
| 合计 | 1,388 | 15,545 | 1,039 | 2,047 | 10,921 | 1,538 |

生成产物：`data.yaml`（相对路径）、`manifest.csv`（1,388 行）、
`augmentation_report.json`。汇总报告见
[`docs/dataset-audit/EPRI_v11_mirror4-report.json`](../docs/dataset-audit/EPRI_v11_mirror4-report.json)。

> **已复核的跨集合重复**：train `img_296...jpg` 与 test `img_23...jpg` 是同一张
> 照片（3680×2456，平均像素差 0.067/255，corr 0.99999）。按当前决定保留全部
> 训练样本，脚本记录了 `reviewed_override: true`；因为 test 保持原样，这张图
> 会同时出现在 train 和 test，评估时需注意。`170810.JPG` 不属于本数据集
> （属于 IDID）。

### 5.1 `EPRI_v11_mirror4_no_good`（删除 good 的三类派生版）

2026-12-10 从 `EPRI_v11_mirror4` 独立复制生成，原始数据集保留。
删除全部 10,921 个 good 框，其余框坐标及图像划分不变，类别重编号为
`0=broken`、`1=flash`、`2=string`（原 string 的 ID 为 3）。
图片中正常绝缘子的像素仍保留，但不再将单片正常绝缘子作为检测类别。

| 划分 | 图片数 | 删除 good 框数 | 保留 broken | 保留 flash | 保留 string | 保留框总数 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| train | 1,200 | 8,892 | 900 | 1,748 | 1,304 | 3,952 |
| valid | 100 | 1,118 | 70 | 204 | 125 | 399 |
| test | 88 | 911 | 69 | 95 | 109 | 273 |
| 合计 | 1,388 | 10,921 | 1,039 | 2,047 | 1,538 | 4,624 |

源数据中没有仅含 good 的图片，转换后也没有空标签。
所有图片为独立副本，已逐文件核对 SHA256；根目录包含 `data.yaml`、`classes.txt`
和 `DERIVATION.json`。原始增强清单和配置放在 `source_provenance/` 供溯源，
其中的类别与统计描述源四类版本。本次转换仅删除 good 类并调整类别编号，
源数据集已有的标注问题和跨集合重复关系没有在此步骤中修正。

生成脚本：[`scripts/create_epri_no_good.py`](../scripts/create_epri_no_good.py)。
生成命令、逐文件 SHA256 清单和汇总：`runs/train/EPRI_v11_mirror4_no_good_creation-local/`；
日志：`runs/logs/EPRI_v11_mirror4_no_good_creation-local.log`。
训练配置：[`configs/datasets/EPRI_v11_mirror4_no_good.yaml`](../configs/datasets/EPRI_v11_mirror4_no_good.yaml)。

---

## 本地开发

- 7 类和 9 类数据集的实体放在 `/home/pan/datasets/`，通过软链接访问；
- `EPRI_v11`、`EPRI_v11_mirror4`、`IDID_V1.2`、`IDID_v6i` 是项目内真实目录，
  直接放在 `datasets/` 下；
- `datasets/` 下还保留了两个 Roboflow 原始 zip：
  - `EPRI Insulators.v11-original-resolution-transformer.yolov8.zip`（423M）
  - `IDID-----.v6i.yolov8.zip`（312M）
  确认解压数据可用后可以删除，不影响训练。

```bash
datasets/insulator          -> /home/pan/datasets/insulator
datasets/power-defects-9cls -> /home/pan/datasets/power-defects-9cls
datasets/EPRI_v11           # 真实目录
datasets/EPRI_v11_mirror4   # 派生产物（四倍镜像增强）
datasets/IDID_V1.2          # 真实目录（EPRI 原始版）
datasets/IDID_v6i           # 真实目录（Roboflow 640 版）
```

新服务器上请把真实目录拷贝到 `datasets/` 下，或重建同样的软链接。
