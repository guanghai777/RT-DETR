# 数据集问题与对齐方案（7 类绝缘子 vs 9 类电力缺陷）

> 分析日期：2026-11-28
> 分析对象：
> - 7 类绝缘子：`/home/pan/datasets/insulator`
> - 9 类电力缺陷：`/home/pan/datasets/power-defects-9cls`
>
> 分析方式：全量标签几何统计（实例数、框大小、框包含关系）+ 抽样可视化核对。
> 抽样可视化见文末附录。

---

## 0. 结论速览

> **2026-11-29 重要更正**：之前“7 类实际只有 6 类”的结论只对 **YOLO 导出标签**成立；XML 原始标注实际有 7 类和 1,092 个 `broken disc` 对象。原因是 XML 类名是 `broken disc`（空格），YOLO 导出时未映射到 `broken_disc`（下划线），整类被丢掉。

1. **XML 原始标注：7 类，6,761 个对象**；其中 `broken disc` 1,092 个，分布在 784 张图。
2. **当前 YOLO 标签：6 类，5,669 个框**；`broken disc` 全部缺失，class 2 为空。**这是导出/类名映射问题，不是数据本身没有这一类。**
3. **多边形标注**：XML 中有 1,391 个对象带 `<polygon>`，覆盖 `110_two_hight_glass`、`Glass_Dirty`、`Glass_Loss`、`Polyme_Dirty` 四个类；`insulator`、`pollution-flashover`、`broken disc` 只有矩形框。YOLO txt 全部是 5 列矩形，不包含多边形。
4. **两个数据集的 `insulator` 语义**：9 类是明确的“绝缘子对象父类”；7 类的 XML 也显示 `insulator` 是对象父类——1,598 张含 `insulator` 的图中，只有 50 张是纯 `insulator`，806 张带污闪，784 张带 `broken disc`（有重叠）。所以 **`insulator` 不是“健康绝缘子”**。
5. **和 9 类对齐时**：`insulator` 可以定义为“所有绝缘子”；但 7 类里有 **1,230 张图（`110_two_hight_glass` / `Glass_Dirty` / `Glass_Loss` / `Polyme_Dirty`）没有 `insulator` 父框**，需要补父框。
6. **推荐顺序**：先修 YOLO 标签（从 XML 恢复 `broken disc`，保持 7 类），再决定是否补 `insulator` 父框。**不要删除 `broken_disc`**；如果论文是 7 类，删掉会少一整类。
7. **无论采用哪个方案，`val.py` 的逐类类别名映射都必须修**，否则类别名会错位（当前 YOLO 标签下是 6 类，修好 XML 后是 7 类）。

---

## 1. 两个数据集概况

| 项 | 7 类绝缘子 | 9 类电力缺陷 |
| --- | --- | --- |
| 实体路径 | `/home/pan/datasets/insulator` | `/home/pan/datasets/power-defects-9cls` |
| 项目内链接 | `datasets/insulator` | `datasets/power-defects-9cls` |
| 配置文件 | [`configs/datasets/insulator.yaml`](../../configs/datasets/insulator.yaml) | [`configs/datasets/power-defects-9cls.yaml`](../../configs/datasets/power-defects-9cls.yaml) |
| 图像数 | 2,828 | 7,972 |
| 标签数 | 2,828 | 7,972 |
| 实例数（YOLO / XML） | **5,669 / 6,761** | 26,345 |
| 标注格式 | XML：bbox + 可选 polygon；YOLO：5 列矩形 | YOLO：5 列矩形 |
| 多边形对象数 | 1,391（4 个类） | 0 |
| 磁盘占用 | 185M | 3.4G |
| 图像尺寸 | 全部 640×640 JPG | 原始分辨率，主流 1920×1080 |
| 平均目标数/图 | 2.00 | 3.30 |
| 中位框面积（原图） | 20,700 px² | 5,390 px² |
| split 映射 | `test -> images/val`、`val -> images/test`（反向） | 标准 `train/val/test` |
| 主要用途 | 当前 7 类主实验 | 0718 论文 9 类复现 |

### 1.1 类别清单

**7 类：**

`insulator`、`110_two_hight_glass`、`broken_disc`、`Glass_Dirty`、`Glass_Loss`、`pollution-flashover`、`Polyme_Dirty`

**9 类：**

`insulator`、`insulator_stringdrop`、`insulator_breakage`、`insulator_flashover`、`damper`、`damper_defect`、`nest`、`junyahuan`、`junyahuanqingxie`

### 1.2 7 类数据集的来源与版本

7 类数据集来自 Roboflow 项目 `project-vmgqx/insulator-faults-detection`。导出包 README 记录：

| 项 | 内容 |
| --- | --- |
| 数据集名 | INSULATOR FAULTS DETECTION |
| 版本 / 时间 | v1，2023-02-17；Roboflow 导出时间 2023-10-25 |
| 图像数 | 2,828 |
| 标注格式 | Pascal VOC（本仓库使用转换后的 YOLO txt） |
| 预处理 | 自动方向校正；Resize 640×640（Stretch）；无数据增强 |
| 许可 | Public Domain |
| 提供方 | Roboflow user |
| URL | <https://universe.roboflow.com/project-vmgqx/insulator-faults-detection> |

> **用户补充**：该数据集来自一篇公开文献，作者使用这个数据集并上传到 Roboflow。
> 具体文献（标题 / DOI / PDF）待补充；补充后应在论文和本仓库中引用，并以文献中的类别定义为准。
> 当前分析基于上述 Roboflow 导出包；如果文献使用的是不同版本或不同 split，数值可能不一致。

### 1.3 标注格式：XML 多边形 vs YOLO 矩形

| 格式 | 内容 |
| --- | --- |
| XML（Pascal VOC） | 每个对象有 `<bndbox>`；其中 1,391 个对象还有 `<polygon>`（5–25 个顶点） |
| YOLO txt | 5 列：`class x_center y_center width height`，只有矩形，不包含多边形 |
| 带多边形的类 | `110_two_hight_glass`（264）、`Glass_Dirty`（501）、`Glass_Loss`（171）、`Polyme_Dirty`（455） |
| 只有矩形的类 | `insulator`（1,830）、`pollution-flashover`（2,448）、`broken disc`（1,092） |

注意：

- 所有 XML 的 `<segmented>` 标签都是 `0`，即使有 `<polygon>`；不要用这个标签判断是否有分割标注；
- YOLO 导出对多边形对象使用的是**多边形的最小外接矩形**；
- XML 类名是 `broken disc`（空格），YOLO 类名是 `broken_disc`（下划线）；**当前 YOLO 导出没有映射上，导致 1,092 个 `broken disc` 对象全部丢失**；
- 如果要训练检测模型，应从 XML 重新生成 YOLO 标签并修正类名映射；如果要训练分割模型，应使用 XML 多边形或重新导出 YOLO-seg/COCO polygon。

![多边形与矩形示例](../assets/dataset_polygon_examples.png)

上图中绿线是多边形，矩形是 bbox；`broken disc` 只有 bbox，没有多边形。

---

## 2. 7 类数据集的实际标注语义

### 2.1 实例与图像分布

| 类别 | XML 对象数 | YOLO 框数 | 出现该类的图像数（XML） |
| --- | ---: | ---: | ---: |
| `insulator` | 1,830 | 1,830 | 1,598 |
| `110_two_hight_glass` | 264 | 264 | 264 |
| `broken_disc` | **1,092** | **0** | **784** |
| `Glass_Dirty` | 501 | 501 | 432 |
| `Glass_Loss` | 171 | 171 | 145 |
| `pollution-flashover` | 2,448 | 2,448 | 806 |
| `Polyme_Dirty` | 455 | 455 | 390 |
| **合计** | **6,761** | **5,669** | 2,828 |

- **XML 比 YOLO 多 1,092 个对象，正好等于 `broken disc` 的数量**；
- 按 XML，类别占比约为：`pollution-flashover` 36.2%、`insulator` 27.1%、`broken_disc` 16.1%、`Glass_Dirty` 7.4%、`Polyme_Dirty` 6.7%、`110_two_hight_glass` 3.9%、`Glass_Loss` 2.5%。

### 2.2 图像级类别组合（XML）

| 组合 | 图像数 |
| --- | ---: |
| `insulator` + `pollution-flashover` | 764 |
| `broken disc` + `insulator` | 742 |
| `Glass_Dirty` | 431 |
| `Polyme_Dirty` | 389 |
| `110_two_hight_glass` | 264 |
| `Glass_Loss` | 145 |
| 只有 `insulator` | **50** |
| `broken disc` + `insulator` + `pollution-flashover` | 42 |
| `Glass_Dirty` + `Polyme_Dirty` | 1 |

关键结论：

- 含 `insulator` 的图 1,598 张，其中：
  - 806 张带 `pollution-flashover`（50.4%）；
  - 784 张带 `broken disc`（49.1%）；
  - 42 张同时带两者；
  - **只有 50 张是纯 `insulator`**（3.1%）；
- **1,230 张图完全没有 `insulator` 框**；
- `insulator` 与 `pollution-flashover`、`broken disc` 同图，但不与 `110_two_hight_glass` / `Glass_Dirty` / `Glass_Loss` / `Polyme_Dirty` 同图；
- 所以 7 类在 XML 里是**部分层级结构**：`insulator` 是污闪和破盘的父框，其余四类是独立类别。

### 2.3 框包含关系

| 类别 | 中位归一化面积 | 与 `insulator` 框的包含关系 | 语义判断 |
| --- | ---: | --- | --- |
| `insulator` | 0.1322 | 父框/对象框 | 绝大多数是整串框 |
| `110_two_hight_glass` | 0.1309 | 0% 包含 | 整组级，偏型号/类型 |
| `broken disc` | **0.0042** | **99.5% 落在 `insulator` 框内** | 局部缺陷区域（伞盘破损） |
| `Glass_Dirty` | 0.1550 | 0% 包含 | 整串/局部混合（污秽状态） |
| `Glass_Loss` | 0.1088 | 0% 包含 | 整串/局部混合（玻璃缺失/破损） |
| `pollution-flashover` | **0.0013** | **99.8% 落在 `insulator` 框内** | 局部缺陷区域 |
| `Polyme_Dirty` | 0.2003 | 0% 包含 | 整串/局部混合（污秽状态） |

- `insulator` 框共 1,830 个，其中 **813 个（44.4%）内部包含 `pollution-flashover` 子框**；
- `broken disc` 对象 1,092 个，其中 **1,087 个（99.5%）落在 `insulator` 框内**；
- 注意：这一行统计基于 XML；当前 YOLO 标签里 `broken disc` 数量为 0。

**但同一类别内部也不是单一粒度。** 按归一化框面积统计：

| 类别 | 面积 <0.01 | <0.03 | <0.05 | 解读 |
| --- | ---: | ---: | ---: | --- |
| `insulator` | 0.9% | 3.6% | 7.8% | 绝大多数是整串框，少量局部/局部串 |
| `110_two_hight_glass` | 0% | 0% | 0% | 全部是整组框 |
| `Glass_Dirty` | 8.8% | 21.2% | 28.3% | 多数整串，但约 1/5 是局部污秽小框 |
| `Glass_Loss` | 9.4% | 16.4% | 22.2% | 混有局部玻璃缺失小框 |
| `pollution-flashover` | 96.9% | 99.9% | 100% | 几乎全是局部缺陷框 |
| `Polyme_Dirty` | 5.1% | 10.3% | 13.4% | 以整串为主，少量局部框 |

这意味着：**不能无条件把 `Glass_Dirty` / `Glass_Loss` / `Polyme_Dirty` 的每个框都复制成 `insulator` 父框**。其中约 10%–20% 的框只覆盖局部缺陷，复制后会得到过小、错误的父框。小框示例见 [附录 9.2](../assets/dataset_small_boxes_7cls.jpg)。

### 2.4 语义结论

7 类的 `insulator` **不能简单理解为“好的绝缘子”**：

- XML 中含 `insulator` 的图共 1,598 张，其中只有 **50 张是纯 `insulator`**；
- 806 张同时有 `pollution-flashover`；
- 784 张同时有 `broken disc`（42 张同时有污闪和破盘）；
- 所以 `insulator` 主要是“绝缘子对象父框”，不是“健康类”。

其余四类没有 `insulator` 父框，是独立大框。因此，7 类的标签体系更接近：

```
类型类：insulator、110_two_hight_glass
状态类：Glass_Dirty、Polyme_Dirty（整串/局部混合）
缺陷类：Glass_Loss（整串/局部混合）
局部缺陷子类：broken_disc、pollution-flashover（小框，落在 insulator 内）
```

这些不同层级被放在同一个平级类别空间里；从标注几何看，层级并不统一。**最终语义应以来源论文的类别定义为准**，本文结论仅基于当前 Roboflow 导出包。

---

## 3. 9 类数据集的实际标注语义

### 3.1 实例与图像分布

| 类别 | 实例数 | 出现该类的图像数 |
| --- | ---: | ---: |
| `insulator` | 17,199 | 5,929 |
| `insulator_stringdrop` | 1,064 | 958 |
| `insulator_breakage` | 1,405 | 1,029 |
| `insulator_flashover` | 2,207 | 985 |
| `damper` | 2,464 | 983 |
| `damper_defect` | 1,015 | 863 |
| `nest` | 396 | 386 |
| `junyahuan` | 218 | 119 |
| `junyahuanqingxie` | 377 | 325 |

### 3.2 图像级类别组合

| 组合 | 图像数 |
| --- | ---: |
| 只有 `insulator` | 2,973 |
| `insulator` + 绝缘子缺陷（三类合计，有重叠） | 2,956 |
| `damper` + `damper_defect` | 475 |
| 只有 `damper` | 434 |
| 只有 `damper_defect` | 388 |
| 只有 `nest` | 312 |
| `junyahuan` + `junyahuanqingxie` | 84 |
| 只有 `junyahuanqingxie` | 241 |
| 只有 `junyahuan` | 35 |

含 `insulator` 的图 5,929 张，其中 **2,956 张（49.9%）带至少一种绝缘子缺陷**。

### 3.3 框包含关系

| 类别 | 中位归一化面积 | 与父框的包含关系 | 语义判断 |
| --- | ---: | --- | --- |
| `insulator` | 0.0101 | 父框/对象框 | 整串绝缘子对象 |
| `insulator_stringdrop` | 0.0031 | 99.9% 落在 `insulator` 框内 | 局部缺陷 |
| `insulator_breakage` | 0.0041 | 99.8% 落在 `insulator` 框内 | 局部缺陷 |
| `insulator_flashover` | 0.0017 | 100% 落在 `insulator` 框内 | 局部缺陷 |
| `damper` | 0.0080 | 独立框，0% 落在 `insulator` 框内 | 正常阻尼器/防振锤 |
| `damper_defect` | 0.0122 | 与 `damper` 包含率 0% | 缺陷阻尼器，独立类别 |
| `nest` | 0.0206 | 独立框 | 鸟巢 |
| `junyahuan` | 0.0065 | 独立框 | 正常均压环 |
| `junyahuanqingxie` | 0.0144 | 与 `junyahuan` 包含率 0% | 均压环倾斜，独立类别 |

- `insulator` 框共 17,199 个，其中 **3,091 个（18.0%）内部包含绝缘子缺陷子框**；
- 其余 14,108 个（82.0%）没有缺陷子框。

### 3.4 语义结论

9 类的 `insulator` 是**明确的绝缘子对象父类**：

- 包含正常绝缘子和带缺陷的绝缘子；
- `insulator_stringdrop` / `insulator_breakage` / `insulator_flashover` 是它的局部缺陷子类；
- **不能把 `insulator` 当成“好的绝缘子”**。

但 9 类内部也不完全统一：

- `damper` / `damper_defect` 是**独立类别**，不是父子框；
- `junyahuan` / `junyahuanqingxie` 也是独立类别；
- 只有绝缘子缺陷采用“父对象 + 子缺陷”的方式。

### 3.5 `insulator_stringdrop` 的实际含义

`insulator_stringdrop` 共 **1,064 个实例 / 958 张图**，中位归一化面积 **0.0031**，99.9% 落在 `insulator` 父框内。

从抽样图看，它标注的不是“整串绝缘子从杆塔上掉落”，而是**绝缘子串中某一段伞裙/金片缺失、脱落形成的缺口**，可理解为“掉串 / 断串 / 缺片”。绿框只框缺口区域，红框仍框整串 `insulator`。

下面三张是**原图分辨率裁剪，未缩放**：

![insulator_stringdrop 示例](../assets/dataset_stringdrop_examples.png)

观察要点：

- 红框是整串 `insulator`，绿框是 `insulator_stringdrop`；
- 绿框内可以看到缺少一片或数片伞裙/金具，金属帽/连接件裸露，形成明显断口；
- 因此它是**局部缺陷**，不是整串目标；检测时通常表现为“整串父框 + 缺口子框”。

论文中建议写：`insulator_stringdrop` = “绝缘子串局部掉串/缺片”（local missing/dropped segment of an insulator string），避免直译成“整串掉落”。

---

## 4. 两个数据集的直接对照

| 项 | 7 类 | 9 类 |
| --- | --- | --- |
| `insulator` 语义 | 对象父类；1,598 张图中只有 50 张纯 `insulator` | 明确的绝缘子对象父类，正常/缺陷都算 |
| 缺陷是否嵌套 | `pollution-flashover` 和 `broken disc` 嵌套 | 三个 `insulator_*` 缺陷全部嵌套 |
| 其他类别 | `110_two_hight_glass` / `Glass_Dirty` / `Glass_Loss` / `Polyme_Dirty` 独立，无父框 | `damper` / `junyahuan` 用独立类别 |
| 含 `insulator` 的图中带缺陷比例 | **96.9%**（1548/1598） | **49.9%**（2956/5929） |
| `insulator` 框中带缺陷比例 | **85.4%**（1563/1830） | **18.0%**（3091/17199） |
| 能否把 `insulator` 当健康类 | **不能** | **不能** |
| 标注粒度 | 类型、状态、缺陷混在一起 | 对象父类 + 缺陷子类为主，damper/junyahuan 例外 |

---

## 5. 核心问题

### P0：YOLO 导出丢失整类 `broken_disc`

- XML 原始标注里有 **1,092 个 `broken disc` 对象**，分布在 784 张图；
- 当前 YOLO 标签里 **0 个**，class 2 为空；
- 原因：XML 类名是 `broken disc`（空格），YOLO 类名是 `broken_disc`（下划线），导出时没有映射上；
- 因此当前 YOLO 训练实际上只学 6 类，mAP 也是 6 类；
- **这不是“数据只有 6 类”，而是导出标签缺了一整类**；
- 修复：从 XML 重新生成 YOLO 标签，把 `broken disc` 映射为 class 2；**不要删除 `broken_disc`**。

### P0：`val.py` 的逐类类别名错位

[`val.py:48-49`](../../val.py#L48-L49)：

```python
length = result.box.p.size          # 当前 YOLO 标签有 GT 的 6 类
model_names = list(result.names.values())  # 7 类名字
```

当前 YOLO 标签下，实际有 GT 的类别索引是 `[0, 1, 3, 4, 5, 6]`，但代码按 `[0, 1, 2, 3, 4, 5]` 取名字，导致从第 3 行开始：

| 表格行 | 实际类别 | 当前显示 |
| --- | --- | --- |
| 1 | `insulator` | `insulator` ✅ |
| 2 | `110_two_hight_glass` | `110_two_hight_glass` ✅ |
| 3 | `Glass_Dirty` | `broken_disc` ❌ |
| 4 | `Glass_Loss` | `Glass_Dirty` ❌ |
| 5 | `pollution-flashover` | `Glass_Loss` ❌ |
| 6 | `Polyme_Dirty` | `pollution-flashover` ❌ |
| — | `Polyme_Dirty` | 不显示 ❌ |

正确写法（无论 6 类还是 7 类都适用）：

```python
ap_idx = result.box.ap_class_index
for i, cls_idx in enumerate(ap_idx):
    model_names[cls_idx],
    result.box.p[i],
    ...
```

### P1：`insulator` 语义不一致，不能直接当健康类

- 7 类（XML）：**85.4%** 的 `insulator` 框带 `pollution-flashover` 或 `broken disc` 子框；
- 9 类：18.0% 的 `insulator` 框带绝缘子缺陷子框；
- 如果论文需要“健康/缺陷”二分类，必须自己派生标签。

### P1：7 类标注粒度混合

- `pollution-flashover`（中位面积 0.13%）和 `broken disc`（0.42%）是局部缺陷小框；
- `Glass_Dirty`、`Polyme_Dirty`、`Glass_Loss`、`110_two_hight_glass` 以整串/整组大框为主（10.9%–20.0%），但也混有局部小框；
- 模型同时学习“整串对象/状态”和“局部小缺陷”，逐类 AP 不能简单横向比较。

### P1：7 类类别语义混合

- `110_two_hight_glass`：更像型号/类型；
- `Glass_Dirty` / `Polyme_Dirty`：更像污秽状态；
- `Glass_Loss` / `broken_disc` / `pollution-flashover`：才是缺陷；
- 这些不同层级被放在同一个平级标签空间里，论文表述需要明确区分。

---

## 6. 对齐方案

### 方案 A：修正 YOLO 标签 + 补 `insulator` 父框（7 类，推荐）

**目标**：

1. 先把 YOLO 导出缺失的 `broken_disc` 恢复，保证 7 类完整；
2. 再让 `insulator` 和 9 类一样表示“所有绝缘子对象”。

**做法**：

1. 新建派生数据集，不覆盖原始数据：
   `/home/pan/datasets/insulator-7cls-all/`
2. 从 XML 重新生成 YOLO 标签，保持 7 类，修正类名映射：

   | XML 类名 | YOLO class id |
   | --- | ---: |
   | `insulator` | 0 |
   | `110_two_hight_glass` | 1 |
   | `broken disc` | 2 |
   | `Glass_Dirty` | 3 |
   | `Glass_Loss` | 4 |
   | `pollution-flashover` | 5 |
   | `Polyme_Dirty` | 6 |

   - 不删除 `broken_disc`；
   - 生成后校验 `broken disc` 数量 = 1,092、总对象数 = 6,761。

3. 补 `insulator` 父框（**不能无条件复制**）：
   - 原本有 `insulator` 框的 1,598 张：保持不变；
   - 没有 `insulator` 框的 1,230 张，按框面积分流：
     - **面积 ≥ 0.03** 的整串级框作为父框候选，复制为 `insulator`；
     - **面积 < 0.03** 的框保留为子标签，不直接当父框；
     - 如果一张图只有小框（预计约 **110 张**），需要人工补一个整串父框；
     - `Glass_Dirty` / `Glass_Loss` 中面积在 0.02–0.05 的边界框需要人工复核；
   - `pollution-flashover` / `broken disc` 图原本已有父框，不重复添加。
   - 选 0.03 作为初始阈值的原因：自动复制约 1,210 个父框，约 110 张图需人工补父框，约 18 个小框需复核；比“全部复制 1,391 个框”更安全。
4. 预期结果（在修正后的 7 类 XML 标签基础上，再补父框）：

   | 项 | 数值 |
   | --- | ---: |
   | 修正后原始对象数 | 6,761（含 `broken_disc` 1,092） |
   | 自动复制父框（≥0.03） | 约 1,210 个 |
   | 需人工补父框的图 | 约 110 张 |
   | 新增父框合计 | 约 1,320 个 |
   | 新 `insulator` 框总数 | 约 3,150 个（原 1,830 + 新增约 1,320） |
   | 新实例总数 | 约 8,081（6,761 + 新增约 1,320） |
   | `insulator` 占比 | 约 39.0% |
   | `pollution-flashover` 占比 | 约 30.3% |
   | `broken_disc` 占比 | 约 13.5% |
   | `Glass_Dirty` / `Polyme_Dirty` / `110_two_hight_glass` / `Glass_Loss` | 约 6.2% / 5.6% / 3.3% / 2.1% |
   | 所有图像都有 `insulator` 父框 | 人工补完后是 |

   > 如果只修 YOLO 标签、不补父框：总对象数 6,761，`insulator` 1,830（27.1%）、`pollution-flashover` 2,448（36.2%）、`broken_disc` 1,092（16.1%）。

5. 新配置：`configs/datasets/insulator-7cls-all.yaml`，`nc: 7`。
6. 重新训练，**不要和旧 YOLO 6 类实验的 mAP 混用**。

**局限**：

- 对面积 ≥0.03 的整串框，父框和子框坐标相同；面积 <0.03 的局部框需要人工补父框，不能同框复制；
- `Glass_Dirty` 中约 8.8%、`Glass_Loss` 中约 9.4% 的框小于 0.01，只覆盖局部污秽/缺失区域；直接复制会得到错误父框（示例见 [附录 9.2](../assets/dataset_small_boxes_7cls.jpg)）；
- 这不等同于 9 类的“整串父框 + 局部缺陷子框”，即使人工补齐，粒度也更粗；
- 论文中要写清楚：这些是“整串级状态/类型标签”，不是局部缺陷定位；
- `110_two_hight_glass` 是类型，`Glass_Dirty` / `Polyme_Dirty` 是状态，不全是缺陷；
- 补齐后 `insulator` 约占 39.0%，仍是最大类之一（`pollution-flashover` 约 30.3%，`broken_disc` 约 13.5%），建议同时报告逐类 AP 和不含 `insulator` 的缺陷类 mAP。

### 方案 B：严格层级对齐（需要重新标注）

**目标**：完全复刻 9 类的“父框整串 + 子框局部缺陷”。

**做法**：

- 对 `Glass_Dirty`、`Polyme_Dirty`、`Glass_Loss` 等重新标注局部缺陷区域；
- 父框框整串绝缘子，子框只框缺陷部位；
- `110_two_hight_glass` 作为类型标签，单独定义；
- 工作量最大，但语义最干净。

**适用**：论文核心贡献依赖“对象 + 局部缺陷”的层级结构，且有人力重新标注。

### 方案 C：只修正 YOLO 标签，不补父框（最小修复）

**做法**：

- 从 XML 重新生成 YOLO 标签，恢复 `broken_disc`，保持扁平 7 类；
- 不做 `insulator` 父框对齐；
- 修 `val.py`；
- 论文注明 `insulator` 主要出现在污闪/破盘图上，其余四类没有父框。

**优点**：修复了整类丢失，改动最小；不需要额外补 1,320 个父框。
**缺点**：`insulator` 仍不能和 9 类的“所有绝缘子父类”直接对齐。
**缺点**：`insulator` 仍是“普通/未细分”语义，不能和 9 类的父类直接对比。

---

## 7. 推荐

| 场景 | 建议 |
| --- | --- |
| 论文主线是 7 类，且需要和 9 类做语义对齐 | **方案 A**：修正 7 类 YOLO 标签 + 补父框 |
| 论文核心是“对象 + 局部缺陷”层级 | **方案 B**：重新标注局部缺陷 |
| 只想尽快修好现有标签 | **方案 C**：只从 XML 恢复 `broken_disc`，保持扁平 7 类，不补父框 |

**当前建议**：

1. **必须做**：从 XML 重新生成 YOLO 标签，恢复 `broken_disc`（1,092 个），否则当前训练少一整类；
2. 如果需要和 9 类对齐，再做方案 A 的补父框；
3. 无论选哪种，都修 `val.py` 的 `ap_class_index` 映射；
4. 论文中不要写“`insulator` = 健康绝缘子”，也不要把旧 YOLO 6 类的 mAP 写成 7 类。

---

## 8. 修复后的 7 类数据集（已生成）

脚本 [`scripts/repair_insulator_labels.py`](../../scripts/repair_insulator_labels.py) 已从 XML 重新生成 7 类 YOLO 标签。

**用法**：

```bash
# 只审计，不写文件
python scripts/repair_insulator_labels.py

# 生成派生数据集
python scripts/repair_insulator_labels.py --apply

# 严格模式：遇到越界框直接报错（默认会 clamp 到图像边界）
python scripts/repair_insulator_labels.py --strict
```

**已生成结果**：

| 项 | 结果 |
| --- | --- |
| 输出目录 | `datasets/insulator-7cls-fixed/` |
| 配置 | [`configs/datasets/insulator-7cls-fixed.yaml`](../../configs/datasets/insulator-7cls-fixed.yaml) |
| 图像 | 2,828（train 2,150 / val 391 / test 287） |
| 对象 | 6,761 |
| `broken_disc` | 1,092（已恢复） |
| 越界框 | 665 个，均为 1 px 越界，已 clamp |
| 非法标签行 | 0 |
| 图像/标签配对 | 完整 |
| 父框 | **未添加**，仍是原始 `insulator` 父框 |

> 脚本只修复 YOLO 标签（恢复 `broken_disc`、修正 1 px 越界），不做去重、不补父框；
> 输出目录中的 `data.yaml` 使用绝对路径，项目内建议使用上面的 `configs/datasets/insulator-7cls-fixed.yaml`。

### 8.1 可选：补 `insulator` 父框（和 9 类对齐）

如果还要让 `insulator` 表示“所有绝缘子对象”，在修复后的数据集上继续做：

- [ ] 对没有 `insulator` 框的 1,230 张图，按面积 ≥0.03 自动复制整串级框作为父框
- [ ] 面积 <0.03 的框保留为子标签，不直接复制
- [ ] 对只有小框的图（预计约 110 张）人工补整串父框
- [ ] 抽查 `Glass_Dirty` / `Glass_Loss` 中 0.02–0.05 的边界框
- [ ] 补完后对象总数 ≈ 8,081，`insulator` ≈ 3,150
- [ ] 每个标签文件 5 列，类别 ID 在 0–6
- [ ] 修 `val.py` 的 `ap_class_index` 映射
- [ ] 重训并记录新实验，不与旧 YOLO 6 类结果混用
- [ ] 论文中说明：
  - [ ] `insulator` = 所有绝缘子对象
  - [ ] `110_two_hight_glass` 是类型，`Glass_Dirty` / `Polyme_Dirty` 是状态
  - [ ] `broken_disc` 和 `pollution-flashover` 是 `insulator` 内的局部缺陷子框
  - [ ] 面积 ≥0.03 的整串框，父/子框同坐标；面积 <0.03 的局部框需要人工补父框

---

### 8.2 5 类派生数据集（已生成）

```bash
python scripts/repair_insulator_labels.py --classes 5 --apply
```

在修复后的 7 类数据上删除 `110_two_hight_glass` 和 `Polyme_Dirty`：

| 项 | 结果 |
| --- | --- |
| 输出目录 | `datasets/insulator-5cls-fixed/` |
| 配置 | [`configs/datasets/insulator-5cls-fixed.yaml`](../../configs/datasets/insulator-5cls-fixed.yaml) |
| 图像 | 2,175（train 1,704 / val 251 / test 220） |
| 对象 | 6,042 |
| 类别 | `insulator`、`broken_disc`、`Glass_Dirty`、`Glass_Loss`、`pollution-flashover` |
| 类别实例数 | 1,830 / 1,092 / 501 / 171 / 2,448 |
| 丢弃图像 | 653 张（只含被删两类） |
| 越界框 | 665 个，均已 clamp |
| 非法标签行 | 0；图像/标签配对完整 |

> 5 类版本的 `broken_disc` 是 class 1（不是 7 类版本中的 class 2）；
> 训练/评估脚本不要混用两套 class id。

---

## 9. 附录：抽样可视化

红框为 `insulator` 父框/整串框，其他颜色为缺陷/状态/类型框。

### 9.1 7 类数据集

![7 类抽样可视化](../assets/dataset_contact_7cls.jpg)

观察要点：

- 第 1 行：`insulator` 红框框整串；`insulator + pollution-flashover` 中青框只框污闪局部；
- 第 2 行：该抽样中 `Glass_Dirty` 橙框、`Glass_Loss` 紫框是整串级大框；
- 第 3 行：`Polyme_Dirty` 品红框、`110_two_hight_glass` 绿框也是整串/整组框。

> 注意：这批抽样恰好挑到整串级框；`Glass_Dirty` / `Glass_Loss` / `Polyme_Dirty` 中还有局部小框，见 9.2。

### 9.2 7 类中的局部小框示例

![7 类局部小框](../assets/dataset_small_boxes_7cls.jpg)

这些框只覆盖局部污秽/玻璃缺失/聚合物污渍，不是整串绝缘子。它们属于“局部缺陷/状态框”，**不能直接复制成 `insulator` 父框**；对应图像需要人工补整串父框，或按方案 B 重新标注。

### 9.3 9 类数据集

![9 类抽样可视化](../assets/dataset_contact_9cls.jpg)

观察要点：

- 第 1 行：`insulator` 红框框整串；`insulator_breakage` 蓝框只框破损局部；
- 第 2 行：`insulator_flashover` 橙框、`insulator_stringdrop` 绿框都是局部小框；
- 第 3 行：`damper` 紫框与 `damper_defect` 青框是**独立框**，不是父子关系；
- 第 4 行：`nest` 品红框是独立目标；
- 第 5 行：`junyahuan` 棕框与 `junyahuanqingxie` 蓝框是**独立框**，不是父子关系。

---

## 10. 参考资料

- 数据集配置：[`configs/datasets/insulator.yaml`](../../configs/datasets/insulator.yaml)、[`configs/datasets/power-defects-9cls.yaml`](../../configs/datasets/power-defects-9cls.yaml)
- 数据集说明：[`datasets/README.md`](../../datasets/README.md)
- 验证脚本：[`val.py`](../../val.py)
- 指标实现：[`ultralytics/utils/metrics.py`](../../ultralytics/utils/metrics.py)
- 相关分析：[`docs/archive/legacy-improve-model-analysis.md`](../archive/legacy-improve-model-analysis.md)、[`docs/archive/legacy-improve-ablation.md`](../archive/legacy-improve-ablation.md)
