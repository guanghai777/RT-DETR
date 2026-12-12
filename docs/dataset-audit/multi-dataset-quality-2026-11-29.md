# 绝缘子数据集质量审查报告

> 审查日期：2026-11-29
> 审查对象：`insulator-5cls-fixed`、`power-defects-9cls`、`EPRI_v11`
> 审查方式：只读审计 + 全量统计 + 抽样目视复核 + 重复候选分析
> 约束：未修改原始数据集、未删除重复图像、未补标注、未调整 split、未训练模型。

---

## 0. 结论摘要

1. **5 类数据集标签修复通过**：2,175 图 / 6,042 对象，`broken_disc` 1,092 个已恢复；类别 ID 0–4 正确；无非法标签行；图像/标签配对完整。
2. **9 类数据集有 4 个非法框**：2 个零宽、2 个零高；其中 2 张图因此没有有效对象。另有 **4 对跨 split 的完全重复图像**（train-val 2、val-test 1、train-test 1），构成明确的数据泄漏。
3. **5 类数据集的 `Glass_Dirty` / `Glass_Loss` 不是 `insulator` 的局部子框**：与 `insulator` 父框包含率为 0%，是独立整图/整串级类别。`broken_disc`、`pollution-flashover` 才是父框内局部缺陷（95.2% / 98.0%）。
4. **`Glass_Loss` 与 `broken_disc` 存在明显语义/粒度重叠**：全量 145 张 `Glass_Loss` 目视复核显示，框可能是整串、整段或 1–3 片盘，不能预先假定它只标“缺失区域”。
5. **目标尺度差异明显**：5 类小目标占 36.4%，9 类 18.6%，EPRI 仅 1.9%。`pollution-flashover`、`broken_disc`、`insulator_flashover` 在 P4/P5 上大量小于 1–2 个特征单元。
6. **跨数据集没有确认的文件级重复**；dHash 近似候选 12,246 对中 5,378 对跨数据集，但抽样显示多数是相似场景/不同裁剪，不能直接当作真实重复。
7. **推荐近期采用方案 B（9 类 + EPRI_v11）做主验证**：两者来源独立、层级清晰；但必须先处理 9 类的 4 对 exact 泄漏，并对 EPRI 的 `good` / `broken` / `flash` 做人工完整性复核。5 类作为补充消融，不强并入主表。

---

## 1. 环境与执行

### 1.1 Git

- 分支：`main`
- 审查开始前工作区干净，`git pull --ff-only origin main` 已是最新。
- 审查期间未修改数据集、未训练模型。
- 新增分析脚本、统计结果和本报告单独提交。

### 1.2 Python 环境

实际运行审计的 Python：

```bash
/home/pan/miniconda3/envs/mujoco310/bin/python
```

| 依赖 | 版本/状态 |
| --- | --- |
| Pillow | 12.3.0 |
| PyYAML | 6.0.3 |
| NumPy | 2.2.6 |
| Matplotlib | 3.10.9 |
| SciPy | 1.15.3 |
| Torch | 2.11.0+cu128 |
| timm / einops / ultralytics | **未安装** |

说明：

- `audit_dataset.py` 及三个分析脚本只需要 Pillow/PyYAML/NumPy/Matplotlib，不需要 Ultralytics；
- 本地 `ultralytics/` 源码存在，但该环境缺少 `timm`、`einops`，因此没有运行 `val.py` 的实际模型验证；
- 本阶段不训练，`val.py` 只做代码级检查。

### 1.3 语法检查

```bash
python -m py_compile \
  scripts/repair_insulator_labels.py \
  scripts/audit_dataset.py \
  val.py
```

结果：通过。

---

## 2. 数据集基础信息与划分

### 2.1 实际路径

| 数据集 | 配置 | 图像目录 |
| --- | --- | --- |
| 5cls | `datasets/insulator-5cls-fixed/data.yaml` | `datasets/insulator-5cls-fixed/images/` |
| 9cls | `configs/datasets/power-defects-9cls.yaml` | `datasets/power-defects-9cls/images/` |
| EPRI_v11 | `configs/datasets/EPRI_v11.yaml` | `datasets/EPRI_v11/{train,valid,test}/images/` |

### 2.2 逻辑 split 与实际目录

| 数据集 | train | val | test | 备注 |
| --- | --- | --- | --- | --- |
| 5cls | `images/train` | `images/test` | `images/val` | 沿用历史反向映射 |
| 9cls | `images/train` | `images/val` | `images/test` | 正常映射 |
| EPRI_v11 | `train/images` | `valid/images` | `test/images` | 正常映射 |

5cls 的实际逻辑划分：

| split | 图像 | 实例 |
| --- | ---: | ---: |
| train | 1,704 | 4,820 |
| val | 220 | 613 |
| test | 251 | 609 |
| 合计 | 2,175 | 6,042 |

9cls：

| split | 图像 | 有效实例 |
| --- | ---: | ---: |
| train | 5,543 | 18,148 |
| val | 1,595 | 5,583 |
| test | 834 | 2,610 |
| 合计 | 7,972 | 26,341 |

EPRI_v11：

| split | 图像 | 实例 |
| --- | ---: | ---: |
| train | 300 | 3,211 |
| val | 100 | 1,517 |
| test | 88 | 1,184 |
| 合计 | 488 | 5,912 |

### 2.3 类别数

| 数据集 | 类别数 | 类别 |
| --- | ---: | --- |
| 5cls | 5 | `insulator`、`broken_disc`、`Glass_Dirty`、`Glass_Loss`、`pollution-flashover` |
| 9cls | 9 | `insulator`、`insulator_stringdrop`、`insulator_breakage`、`insulator_flashover`、`damper`、`damper_defect`、`nest`、`junyahuan`、`junyahuanqingxie` |
| EPRI_v11 | 4 | `broken`、`flash`、`good`、`string` |

---

## 3. 标签修复结果

### 3.1 7 类修复版

来自 `datasets/insulator-7cls-fixed/repair_report.json`：

| 项 | 结果 |
| --- | ---: |
| 源图像 | 2,828 |
| 保留图像 | 2,828 |
| 源对象 | 6,761 |
| 保留对象 | 6,761 |
| `broken_disc` | 1,092 |
| 越界框 | 665（全部 1 px，已 clamp） |
| 非法标签行 | 0 |
| 图像/标签配对 | 完整 |

### 3.2 5 类派生版

来自 `datasets/insulator-5cls-fixed/repair_report.json`：

| 项 | 结果 |
| --- | ---: |
| 保留图像 | 2,175 |
| 丢弃图像 | 653（只含 `110_two_hight_glass` / `Polyme_Dirty`） |
| 保留对象 | 6,042 |
| 越界框 | 665（已 clamp） |
| 非法标签行 | 0 |
| 图像/标签配对 | 完整 |

5 类实际类别分布：

| class id | 类别 | 实例数 |
| ---: | --- | ---: |
| 0 | `insulator` | 1,830 |
| 1 | `broken_disc` | 1,092 |
| 2 | `Glass_Dirty` | 501 |
| 3 | `Glass_Loss` | 171 |
| 4 | `pollution-flashover` | 2,448 |
| 合计 | | 6,042 |

### 3.3 原始数据未被覆盖

- 修复脚本只读取 `/home/pan/datasets/insulator`，输出到 `datasets/insulator-7cls-fixed` 和 `datasets/insulator-5cls-fixed`；
- 原始 XML/TXT/图像未写入；
- 5 类派生版未添加父框，未去重。

---

## 4. 完整性、标注异常与类别覆盖

### 4.1 5cls

- 审计图像：2,175；
- 有效对象：6,042；
- `issues.csv`：0 条；
- 每个 split 的类别均有实例；
- val/test 的类别覆盖：

| split | insulator | broken_disc | Glass_Dirty | Glass_Loss | pollution-flashover |
| --- | ---: | ---: | ---: | ---: | ---: |
| train | 1,481 | 867 | 359 | 120 | 1,993 |
| val | 186 | 130 | 56 | 16 | 225 |
| test | 163 | 95 | 86 | 35 | 230 |

### 4.2 9cls

- 审计图像：7,972；
- 有效对象：26,341；
- 标签行总数约 26,345，**4 条非法框**：
  - `(9).txt` 第 4 行：class 0，宽度 0；
  - `000181_000001.txt` 第 1 行：class 5，高度 0；
  - `000181_000003.txt` 第 1 行：class 5，高度 0；
  - `b7 (226).txt` 第 2 行：class 2，宽度 0。
- 上述 4 张图中，`000181_000001` 和 `000181_000003` **没有有效对象**，实际有效对象图像数为 7,970；
- 未修改这些标注，只记录。

### 4.3 EPRI_v11

- 审计图像：488；
- 有效对象：5,912；
- `issues.csv`：0 条；
- 类别实例：

| 类别 | 实例 | 图像 |
| --- | ---: | ---: |
| `string` | 560 | 488 |
| `good` | 4,252 | 474 |
| `broken` | 364 | 255 |
| `flash` | 736 | 242 |

### 4.4 是否存在空类别

- 5cls：无空类别；
- 9cls：无空类别（4 条非法框除外）；
- EPRI：无空类别。

---

## 5. 重复图像与数据泄漏

### 5.1 完全重复（file_exact / pixel_exact）

| 项 | 结果 |
| --- | ---: |
| `file_exact` 对 | 11 |
| `pixel_exact` 对 | 0 |
| 其中跨 split | 4 |
| 其中同 split | 7（train-train 5，val-val 2） |
| 跨数据集 | 0 |
| exact 簇 | 11 个，全部 size=2 |
| 涉及图像 | 22 |

全部 11 对都在 **9cls** 内。确认的跨 split 泄漏：

| 数据集 | split A | split B | 文件 A | 文件 B |
| --- | --- | --- | --- | --- |
| 9cls | train | val | `E306.jpg` | `E301.jpg` |
| 9cls | train | val | `E307.jpg` | `E302.jpg` |
| 9cls | val | test | `E303.jpg` | `E308.jpg` |
| 9cls | train | test | `zoomed_0028.jpg` | `zoomed_0508.jpg` |

> 这是**文件级完全重复**，属于明确的数据泄漏。未删除；建议在正式实验前从 train/val 或 test 中保留一侧，并记录处理规则。

同 split 的完全重复：

- train-train：`(126)/(128)`、`10392/10954`、`E305/E310`、`zoomed_0177/zoomed_0353`、`zoomed_0318/zoomed_0363`；
- val-val：`10376/10377`、`E304/E309`。

### 5.2 近似重复候选（near_dhash）

审计命令使用 `--threshold 4`，8 方向镜像 dHash：

| 项 | 数量 |
| --- | ---: |
| 近似候选对 | 12,246 |
| 同 split | 4,175 |
| 数据集内跨 split | 2,693 |
| 跨数据集 | 5,378 |
| 候选簇 | 1,146 |
| 涉及图像 | 4,895 |
| 最大候选簇 | 396 张 |
| 跨数据集候选簇 | 465 |
| 跨 split 候选簇 | 751 |

跨数据集候选对：

| 数据集组合 | 近似候选对 |
| --- | ---: |
| 5cls vs 9cls | 2,933 |
| 5cls vs EPRI_v11 | 1,619 |
| 9cls vs EPRI_v11 | 826 |

距离分布：

| 距离 | 0 | 1 | 2 | 3 | 4 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 全部近似对 | 8,132 | 1,043 | 523 | 961 | 1,587 |
| 跨数据集近似对 | 4,404 | 679 | 55 | 92 | 148 |

**重要限制**：

- dHash 只是候选检测；8,132 对距离为 0 并不代表像素相同；
- 目视抽查的跨数据集候选多为相似构图、不同裁剪/不同场景，不是文件级重复；
- 最大 396 张候选簇把三个数据集连在一起，属于明显的过度合并，不能当作真实重复簇；
- 不能据此删除图像或判定跨数据集泄漏。

### 5.3 结论

- **确认泄漏**：9cls 内 4 对跨 split 完全重复；
- **未确认泄漏**：跨数据集没有文件级完全重复；近似候选需要人工复核；
- **5cls**：0 对完全重复；近似候选 2,491 对（独立审查），同 split 1,653，跨 split 838（train-val 412、train-test 392、val-test 34，按逻辑 split）；
- **EPRI_v11**：0 对完全重复；近似候选 3 对（train-train 2、test-train 1）。

并排对比图（重点候选，A|B）保存在：

```text
runs/dataset-audit/all/analysis/duplicate-pairs/
```

其中 exact 对比优先覆盖 9cls 的 train-val / val-test / train-test；near 对比优先覆盖跨数据集候选。

> 按本次审计，若把 9cls 的官方 split 直接用于论文，train-val/train-test/val-test 的 4 对 exact 重复必须处理或明确说明。

---

## 6. 标注质量复核

### 6.1 5cls `Glass_Loss`（全量 145 张）

- 框的粒度不统一：整串、整段、1–3 片盘都存在；
- 框内常包含相邻正常盘，不是严格“缺失区域”；
- 与 `broken_disc` 的视觉形态高度重叠：都能看到破损/缺失玻璃盘；
- 存在少量看起来更像整串/整组而非局部缺失的框。

**结论**：不能预先假定 `Glass_Loss` 是局部缺陷子框。当前标注更适合视为“整串/局部混合的玻璃缺失/破损类别”；与 `broken_disc` 的边界需要人工规则。详见 `annotation-review.md`。

### 6.2 5cls `broken_disc`（抽样 60 张）

- 框同样存在整串、整段、单盘/多盘多种粒度；
- 破损/缺失盘可见，但框常包含相邻正常盘；
- 与 `Glass_Loss` 形态重叠，单看图像难以稳定区分。

### 6.3 5cls `Glass_Dirty`（抽样 60 张）

- 多数框覆盖整串/整段，少数只覆盖 1–2 片；
- 污秽通常沿盘面分布，框内常含正常盘；
- 与 `pollution-flashover` 可能存在视觉重叠（发黑/污染/烧蚀）；
- 父框统计：`Glass_Dirty` 与 `insulator` 包含率 **0%**，是独立整图级类别，不是局部子框。

### 6.4 5cls `pollution-flashover`（抽样 60 张）

- 典型的密集小目标：单张图常有多个小框沿串排列；
- 部分框对应明显黑色/烧蚀/污闪区域，也有框落在接近正常盘面的位置；
- 框的大小、数量和范围不统一，存在漏标/误标/重叠框可能；
- 是 5cls 中最需要人工复核的类别。

### 6.5 9cls

- `insulator_stringdrop`：原图分辨率样本确认是串上局部缺失/掉落伞裙形成的缺口，不是整串掉落；
- `insulator_breakage` / `insulator_flashover`：位于 `insulator` 父框内，属于局部缺陷；抽样 20 张可见破损/闪络，但边界需高分辨率复核；
- `damper`、`damper_defect`、`nest`、`junyahuan`、`junyahuanqingxie`：与 `insulator` 无包含关系，是独立组件/目标类别，不参与绝缘子缺陷父子统计。

### 6.6 EPRI_v11

- `string`：整串框基本合理；部分多串图像只标了部分串，存在漏标可能；
- `good`：单盘/少量盘；`good` 数量相对串盘数偏少（每串平均约 7.6 个 `good`），存在漏标可能；
- `broken` / `flash`：99% 以上落在 `string` 父框内，符合局部缺陷结构；抽样可见破损/闪络，但个别串可能有未标出缺陷；
- 原始高分辨率图缩放到 640 后细节损失明显，小缺陷边界应在原图复核。

---

## 7. 目标尺度分析

### 7.1 预处理确认

- 训练：`ultralytics/models/rtdetr/val.py:37` 使用 `v8_transforms(..., stretch=True)`；
- 验证：`RTDETRDataset.load_image(rect_mode=False)` 会把图像**拉伸**到 `imgsz × imgsz`；
- 因此本次统计使用 `--resize stretch`，统一按 640×640 网络输入统计。
- 该统计是“统一网络输入尺度下的自定义统计”，不是 COCO 官方原图尺度指标。

### 7.2 整体 S/M/L

| 数据集 | 实例数 | Small | Medium | Large | Small% | Medium% | Large% | 最短边中位数 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 5cls | 6,042 | 2,199 | 1,456 | 2,387 | 36.4% | 24.1% | 39.5% | 38.0 |
| 9cls | 26,341 | 4,894 | 14,446 | 7,001 | 18.6% | 54.8% | 26.6% | 41.1 |
| EPRI_v11 | 5,912 | 114 | 4,512 | 1,286 | 1.9% | 76.3% | 21.8% | 51.7 |

### 7.3 重点类别尺度

| 数据集 | 类别 | 实例 | 面积中位 | 最短边中位 | 最短边 p10–p90 | S/M/L% |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| 5cls | `broken_disc` | 1,092 | 1,722 | 32.0 | 17.0–60.0 | 29.5 / 68.1 / 2.4 |
| 5cls | `pollution-flashover` | 2,448 | 520 | 18.0 | 10.0–35.0 | 76.3 / 23.0 / 0.7 |
| 5cls | `Glass_Dirty` | 501 | 63,373 | 177.0 | 46.0–476.0 | 0.8 / 16.2 / 83.0 |
| 5cls | `Glass_Loss` | 171 | 44,550 | 185.0 | 65.0–313.0 | 2.9 / 10.5 / 86.5 |
| 9cls | `insulator_stringdrop` | 1,064 | 1,284 | 30.6 | 18.6–40.6 | 19.2 / 79.5 / 1.3 |
| 9cls | `insulator_breakage` | 1,404 | 1,661 | 30.3 | 15.3–61.0 | 33.1 / 63.6 / 3.3 |
| 9cls | `insulator_flashover` | 2,207 | 708 | 21.0 | 12.3–39.0 | 67.0 / 32.1 / 0.9 |
| EPRI | `broken` | 364 | 4,336 | 51.6 | 28.7–94.7 | 5.8 / 75.0 / 19.2 |
| EPRI | `flash` | 736 | 4,531 | 54.4 | 32.3–101.1 | 0.1 / 81.4 / 18.5 |
| EPRI | `good` | 4,252 | 3,671 | 48.5 | 30.4–86.0 | 2.2 / 85.4 / 12.5 |
| EPRI | `string` | 560 | 55,969 | 125.3 | 67.8–316.8 | 0.0 / 1.8 / 98.2 |

### 7.4 特征层几何投影

按最短边 / stride 统计：

| 数据集 | 类别 | P3 <1 单元 | P3 <2 单元 | P4 <1 单元 | P4 <2 单元 | P5 <1 单元 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 5cls | `broken_disc` | 0.2% | 8.2% | 8.2% | 49.3% | 49.3% |
| 5cls | `pollution-flashover` | 2.6% | 35.4% | 35.4% | 84.6% | 84.6% |
| 5cls | `Glass_Dirty` | 0.0% | 0.2% | 0.2% | 3.2% | 3.2% |
| 5cls | `Glass_Loss` | 0.0% | 0.0% | 0.0% | 4.7% | 4.7% |
| 9cls | `insulator_stringdrop` | 1.8% | 6.9% | 6.9% | 59.5% | 59.5% |
| 9cls | `insulator_breakage` | 0.3% | 11.5% | 11.5% | 53.7% | 53.7% |
| 9cls | `insulator_flashover` | 0.3% | 25.4% | 25.4% | 81.2% | 81.2% |
| EPRI | `broken` | 0.3% | 2.2% | 2.2% | 16.5% | 16.5% |
| EPRI | `flash` | 0.0% | 0.0% | 0.0% | 9.2% | 9.2% |

> 几何投影不是有效感受野；不能直接据此判定模型一定能/不能检测。但它说明：`pollution-flashover`、`insulator_flashover`、`broken_disc` / `insulator_breakage` 对 P4/P5 来说非常小，P2/P3 更关键。

---

## 8. 父子框关系

父类：5cls/9cls 为 `insulator`，EPRI 为 `string`。
包含率 = 缺陷框被父框覆盖（intersection / child area）≥ 0.95 的比例。
R = 缺陷框面积 / 父框面积。

| 数据集 | 缺陷类 | 实例 | 被父框覆盖 | R p50 | 父框数 | 有缺陷的父框 | 每父框平均缺陷数 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 5cls | `broken_disc` | 1,092 | 95.2% | 0.0239 | 1,830 | 1,523 | 1.88 |
| 5cls | `pollution-flashover` | 2,448 | 98.0% | 0.0103 | 1,830 | 1,523 | 1.88 |
| 5cls | `Glass_Dirty` | 501 | **0%** | — | 1,830 | 1,523 | 1.88 |
| 5cls | `Glass_Loss` | 171 | **0%** | — | 1,830 | 1,523 | 1.88 |
| 9cls | `insulator_stringdrop` | 1,064 | 98.9% | 0.0201 | 17,198 | 2,999 | 0.27 |
| 9cls | `insulator_breakage` | 1,404 | 98.9% | 0.0180 | 17,198 | 2,999 | 0.27 |
| 9cls | `insulator_flashover` | 2,207 | 99.9% | 0.0087 | 17,198 | 2,999 | 0.27 |
| EPRI | `broken` | 364 | 99.2% | 0.0586 | 560 | 538 | 9.30 |
| EPRI | `flash` | 736 | 99.9% | 0.0811 | 560 | 538 | 9.30 |
| EPRI | `good`（正常） | 4,252 | 96.8% | 0.0631 | 560 | 538 | 9.30 |

关键点：

- **5cls 的 `Glass_Dirty` / `Glass_Loss` 完全不在 `insulator` 父框内**：它们是独立类别，不能按“局部缺陷子框”处理。
- 5cls 的 `broken_disc` / `pollution-flashover` 是父框内小缺陷，R 中位数约 2.4% / 1.0%。
- 9cls 的 `damper` / `damper_defect` / `nest` / `junyahuan` / `junyahuanqingxie` 与 `insulator` 包含率为 0%，是独立组件/目标，不纳入绝缘子缺陷父子关系。
- EPRI 的 `broken` / `flash` 是 `string` 内局部缺陷；`good` 是正常盘，单独统计，不作为缺陷。
- EPRI 每串平均约 9.3 个 `good`+`broken`+`flash` 框，`good` 可能只覆盖部分盘（见标注复核）。

---

## 9. `val.py` 评价指标检查

检查对象：[`val.py`](../../val.py)

| 检查项 | 结果 |
| --- | --- |
| 逐类 AP 使用 `result.box.ap_class_index` | ✅ 第 49 行 |
| 类别 ID 与 AP 行对应 | ✅ `model_names[int(class_ids[idx])]` |
| 测试集缺类时类别名不错位 | ✅ 使用 `ap_class_index`，不再按 0..N-1 截断 |
| mAP50 | ✅ `result.box.ap50[idx]` |
| mAP75 | ✅ `result.box.all_ap[idx, 5]`（0.50→0.95，index 5=0.75） |
| mAP50:95 | ✅ `result.box.ap[idx]` |
| 缺陷宏平均 | ✅ 对 `defect_rows` 取均值；若缺预期缺陷，打印警告并不输出完整缺陷行 |
| 缺陷类别列表 | ✅ 覆盖 9cls / 5cls / EPRI 的缺陷类 |
| `paper_data.txt` | ✅ 第 115 行写入 |
| 语法 | ✅ `py_compile` 通过 |

纯缺陷宏平均范围：

| 数据集 | 缺陷类 |
| --- | --- |
| 9cls | `insulator_stringdrop`、`insulator_breakage`、`insulator_flashover` |
| 5cls | `broken_disc`、`Glass_Dirty`、`Glass_Loss`、`pollution-flashover` |
| EPRI_v11 | `broken`、`flash` |

注意：

- 本阶段没有权重/Ultralytics 运行环境，未做实际 val；以上是代码级检查。
- `val.py` 的 `defect_names` 覆盖范围内包含 `Polyme_Dirty` 等当前数据集没有的类；因为 `expected_defects` 从 `model_names` 取交集，不会误报。
- 如果模型 names 中完全缺少某个预期缺陷类，当前逻辑只能在“names 中存在但 GT 缺失”时警告；这是已知局限，三套数据集的实际 names 都齐全，不影响本轮。

---

## 10. 数据集选择建议

| 方案 | 内容 | 优点 | 风险/限制 |
| --- | --- | --- | --- |
| A | 9cls + 5cls | 覆盖更多玻璃/聚合物缺陷；5cls 已修复 `broken_disc` | 5cls 的 `Glass_Dirty`/`Glass_Loss` 无父框、粒度混合、与 `broken_disc` 重叠；两套类别语义不完全一致 |
| B | 9cls + EPRI_v11 | 两套独立来源；均有父子结构；EPRI 是公开 4 类基准 | 9cls 有 4 对 exact 跨 split 泄漏；EPRI `good`/`broken`/`flash` 需人工完整性复核 |
| C | 9cls + 5cls + EPRI_v11 | 覆盖面最大，可做跨数据集稳健性 | 标注体系差异最大；12,246 个近似候选需要人工筛选；5cls 语义问题未解决 |
| D | 5cls 清洗后再实验 | 可专注玻璃/聚合物缺陷 | 数据量小（2,175 图），标注规则未定，不适合单独支撑主结论 |

**推荐：近期以方案 B 为主。**

理由：

1. 9cls 与 EPRI 来源独立，能形成“内部数据 + 外部公开数据”的验证结构；
2. 两套都有明确的 `insulator`/`string` 父框和局部缺陷，适合分析方法1在“整体 + 局部”上的不足；
3. 5cls 的 0% 父框问题和 `Glass_Loss`/`broken_disc` 语义重叠会污染“局部缺陷”结论，适合作为补充实验，而不是主验证；
4. 方案 C 只有在完成 9cls exact 去重、5cls 语义规则和跨数据集近似候选人工复核后才建议。

**正式实验前必须处理**：

- 9cls 的 4 对跨 split exact 重复（保留一侧或记录排除规则）；
- 9cls 的 4 个非法框 / 2 张无有效对象图像；
- EPRI `good`/`broken`/`flash` 的人工完整性抽查；
- 5cls 若纳入：先定义 `Glass_Dirty`/`Glass_Loss` 的整串/局部规则和是否补父框。

---

## 11. 对模型改进的启发（研究假设）

以下仅基于数据特征，不是模型结论；需结合方法1实际检测结果验证。

1. **小目标检测**：`pollution-flashover`、`insulator_flashover`、`broken_disc` 在 P4/P5 上大量小于 1–2 个特征单元；P2/P3 高分辨率特征、浅层检测头、更高输入分辨率或多尺度训练可能更关键。
2. **细粒度缺陷特征**：`Glass_Loss`/`broken_disc` 的破损/缺失边界小且对比度低；高分辨率分支、局部注意力、边缘/纹理增强可能有用。
3. **整体与局部协同**：9cls/EPRI 的“父框 + 子缺陷”结构明显；关系建模、父框引导的局部 ROI、层级检测头或辅助父类分支值得尝试。
4. **极端尺度差异**：EPRI 的 `string` 很大、`good`/`broken`/`flash` 很小；5cls 的 `Glass_Dirty`/`Glass_Loss` 很大、`pollution` 很小；多尺度特征选择和动态分配可能比单一尺度更稳。
5. **复杂背景/域差异**：5cls 背景从地面特写到航拍都有；EPRI 为高分辨率航拍；跨数据集验证需要域适应或更强增强。
6. **类别不均衡**：5cls `pollution-flashover` 占 40.5%，`Glass_Loss` 仅 2.8%；9cls `insulator` 占 65.3%；EPRI `good` 占 71.9%。重采样、focal/reweight、copy-paste 等需要结合验证集设计。
7. **数据质量优先**：9cls 的 exact 泄漏和 5cls 的语义/父框问题会直接影响结论；在模型改进前先固定数据口径，否则难以归因。

---

## 12. 尚未完成 / 需要人工确认

- [ ] 9cls 的 4 对 exact 重复如何处理（保留哪一侧、是否重新划分）；
- [ ] 9cls 的 4 个非法框是否修正（本轮未改）；
- [ ] 5cls `Glass_Loss` 与 `broken_disc` 的类别边界规则；
- [ ] 5cls `Glass_Dirty` / `Glass_Loss` 是否需要补 `insulator` 父框；
- [ ] 5cls `pollution-flashover` 的漏标/误标/重叠框人工复核；
- [ ] EPRI `good`/`broken`/`flash` 的完整性抽查（尤其 `good` 是否漏标）；
- [ ] 跨数据集 5,378 个 near 候选的人工确认（本轮只抽样目视，不判定为真实重复）；
- [ ] `val.py` 实际运行验证（需要权重和完整 Ultralytics 环境；本阶段不训练）。

---

## 13. 产物与复现

### 13.1 轻量结果

- `docs/dataset-audit/`：统计 JSON/CSV、重复汇总、父子框、标注复核记录、复现说明；
- `docs/dataset-audit/annotation-review.md`：目视复核记录。

### 13.2 大体积结果（`runs/`，不入库）

- `runs/dataset-audit/insulator-5cls/`：5cls 独立审查；
- `runs/dataset-audit/all/`：三数据集联合审查，含 `objects.csv`、`duplicates.csv`、抽样图；
- `runs/dataset-audit/all/analysis/`：重复对/簇分析、并排对比图；
- `runs/dataset-audit/analysis/`：尺度/类别/父子框 CSV；
- `runs/dataset-audit/figures/`：PNG+PDF 图表（fig1–fig9）。

### 13.3 关键图

- 类别实例分布：`runs/dataset-audit/figures/fig1_class_instances.png`
- split 类别分布：`fig2_split_class_distribution.png`
- 归一化面积：`fig3_relative_area.png`
- S/M/L：`fig4_sml.png`
- 最短边 / 长宽比：`fig5_shortest_side.png`、`fig6_aspect_ratio.png`
- 父子框：`fig7_parent_child.png`
- 共现矩阵：`fig8_cooccurrence.png`
- 重复候选：`fig9_duplicates.png`

### 13.4 实际执行命令

```bash
git status
git branch --show-current
git log -5 --oneline
git pull --ff-only origin main

python -m py_compile scripts/repair_insulator_labels.py scripts/audit_dataset.py val.py

python scripts/audit_dataset.py datasets/insulator-5cls-fixed/data.yaml \
  --imgsz 640 --resize stretch --threshold 4 --samples 20 \
  --full-class Glass_Loss --output runs/dataset-audit/insulator-5cls

python scripts/audit_dataset.py \
  datasets/insulator-5cls-fixed/data.yaml \
  configs/datasets/power-defects-9cls.yaml \
  configs/datasets/EPRI_v11.yaml \
  --imgsz 640 --resize stretch --threshold 4 --samples 20 \
  --full-class Glass_Loss --output runs/dataset-audit/all

python scripts/analyze_duplicate_report.py \
  runs/dataset-audit/all/duplicates.csv \
  --objects runs/dataset-audit/all/objects.csv \
  --output runs/dataset-audit/all/analysis

python scripts/analyze_dataset_audit.py \
  --audit runs/dataset-audit/all \
  --output runs/dataset-audit/analysis \
  --figures runs/dataset-audit/figures

python scripts/analyze_parent_child.py \
  datasets/insulator-5cls-fixed/data.yaml \
  configs/datasets/power-defects-9cls.yaml \
  configs/datasets/EPRI_v11.yaml \
  --output runs/dataset-audit/analysis/parent-child
```

---

## 14. 最终状态

- 数据集：未修改；
- 训练：未启动；
- 标签修复：已使用已有修复版；
- 审计：5cls 独立 + 三数据集联合完成；
- 重复：9cls 内部 4 对 exact 跨 split 泄漏确认；跨数据集无 exact 确认；
- 标注：5cls `Glass_Loss` 全量目视，其他类别抽样；发现混合粒度/父框缺失/潜在漏标；
- 输出：轻量结果在 `docs/dataset-audit/`，大结果在 `runs/dataset-audit/`；
- Git：分析脚本、报告和轻量结果提交并推送（提交信息见最终反馈）。
