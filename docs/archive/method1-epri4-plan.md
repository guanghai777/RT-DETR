# 方法1 在 EPRI_v11_mirror4（数据集2）上的实验计划

> 历史归档（2026-12-12 整理）：EPRI 四分类方法一的历史实验计划。已有结果见 [方法一结果](../reports/method1-epri4-power9.md)；配置说明见 [配置目录](../../configs/experiments/method1-epri/README.md)。历史准备状态不代表当前任务。


> 日期：2026-11-30
> 方法1：0718 已发表论文《基于改进 RT-DETR 的轻量化绝缘子检测》
> 数据集2：`datasets/EPRI_v11_mirror4`（Roboflow EPRI Insulators v11 + 训练集四向镜像）
> 对应配置：`configs/experiments/method1-epri/`
>
> 本阶段只做实验准备：不修改方法1网络结构、不改数据集1、不启动方法2、不自动跑全部正式训练。

---

## 1. 实验目标

1. 验证 0718 方法1（C2f_LGLB + RFPN + LRSA-AIFI）在 EPRI 专用绝缘子数据集上的检测性能。
2. 验证方法1相对 RT-DETR-R18 的轻量化优势（Params / GFLOPs / FPS）。
3. 用 5 组消融（基线、3 个单模块、完整方法）判断各模块在 EPRI 数据上的适用性，为方法2设计提供依据。

---

## 2. 数据集验收

### 2.1 来源与派生

| 项 | 内容 |
|---|---|
| 源数据 | `datasets/EPRI_v11`（Roboflow EPRI Insulators v11，488 张原图） |
| 派生脚本 | `scripts/augment_epri_dataset.py` |
| 派生数据 | `datasets/EPRI_v11_mirror4`（1.5 GB） |
| 数据配置 | `configs/datasets/EPRI_v11_mirror4.yaml` |
| 增强范围 | **仅 train**：原图 + 水平镜像 h + 垂直镜像 v + 180° 旋转 d |
| valid/test | 原样复制，未增强；与源数据逐字节一致 |
| 镜像格式 | JPEG quality 95、4:4:4 无色度抽样 |
| 标注 | YOLOv8 5 列矩形；镜像框同步变换（h/d 翻转 x，v/d 翻转 y，w/h 不变） |
| 验收报告 | `docs/dataset-audit/EPRI_v11_mirror4-report.json`、`datasets/EPRI_v11_mirror4/augmentation_report.json`、`manifest.csv` |

### 2.2 规模与类别

4 类：`broken`(0)、`flash`(1)、`good`(2)、`string`(3)。`good`/`string` 是非缺陷类；缺陷类为 `broken`、`flash`。

| split | 图像 | 实例 | broken | flash | good | string | 说明 |
|---|---:|---:|---:|---:|---:|---:|---|
| train | 1200 | 12844 | 900 | 1748 | 8892 | 1304 | 300 原图 × 4 |
| valid | 100 | 1517 | 70 | 204 | 1118 | 125 | 未增强；训练中选 best.pt |
| test | 88 | 1184 | 69 | 95 | 911 | 109 | 未增强；只用于最终评价 |
| 合计 | 1388 | 15545 | 1039 | 2047 | 10921 | 1538 | |

补充验收（2026-11-30 本地复核）：

- 每个 split 的图像与 label 一一对应，无缺失、无孤儿；label 无空文件；类别 id 均在 0–3；坐标均在 [0,1]，w/h > 0。
- 图像格式复核（2026-12-01）：1388 张全部为 JPEG；train 的 900 张镜像变体均为 4:4:4
  （`JpegImagePlugin.get_sampling()==0`），300 张 train 原图沿用源 JPEG（抽样为 4:2:0）；
  valid/test 为源 JPEG 原样复制。
- valid/test 与源 `datasets/EPRI_v11` 逐文件 SHA-256 对比：100/100、88/88 图像及对应 label
  全部 byte-identical，文件名集合一致。
- 类别实例数与 `augmentation_report.json` 完全一致（train 12844 / valid 1517 / test 1184）。
- manifest 1388 行：original 488、h 300、v 300、d 300；逐条复核镜像 label 变换
  0 处不一致、镜像与源图尺寸 0 处不一致、manifest 文件 0 缺失。
- 图像尺寸：三个 split 均以原始高分辨率为主（常见 4512×3008、6000×4000、5520×3680、3680×2456 等）；train 抽样 80 张出现 10 种尺寸，其中 31 张为 4512×3008，个别为 1618×1080。镜像变体与源图同尺寸；报告中 `resolution_mismatches=0`。
- 跨 split 近似重复：`train/img_296...jpg` 与 `test/img_23...jpg` 为同一张照片（corr=0.9999899）。test 必须保持不变，用户已确认保留并在报告中记录 override；这不是镜像增强新引入的泄漏，但评价时需注明。
- **验收结论：通过（保留上述 1 条已记录的 train/test 近似重复）。**

### 2.3 split 映射

本数据集采用**正常映射**（`val→valid`、`test→test`），不像数据集1那样把 `val`/`test` 指向的目录名对调。
“与数据集1相反”仅指这一点，**不是整个 split 顺序反过来**：两边的 `train` 都指向训练目录。

| yaml 键 | 数据集2：EPRI_v11_mirror4 | 数据集1：insulator.yaml |
|---|---|---|
| `train` | `train/images`（1200） | `images/train`（2150） |
| `val` | `valid/images`（100） | **`images/test`（287）** |
| `test` | `test/images`（88） | **`images/val`（391）** |

用途：

- 训练中每个 epoch 在 `val` 上验证并选 `best.pt`：数据集2用 valid 100 张；数据集1用 `images/test` 287 张。
- 最终 `val.py --split test`：数据集2用 test 88 张；数据集1用 `images/val` 391 张。
- 因此所有命令都必须显式传 `--data`，不同数据集的 `val`/`test` 数字不能混用。

---

## 3. 5 组模型配置

所有模型均为 **4 类**，解码器保持 0718 论文设置 `RTDETRDecoder [nc, 256, 300, 4, 8, 3]`。
实验用 YAML 位于 `configs/experiments/method1-epri/models/`，由仓库已有 YAML 复制，**仅把 `nc` 改为 4**（逐行 diff 已确认）。

| 编号 | 因素 A：C2f_LGLB | 因素 B：RFPN | 因素 C：LRSA-AIFI | 实验 YAML | 来源 YAML |
|---|:---:|:---:|:---:|---|---|
| M1-000 | × | × | × | `M1-000-rtdetr-r18.yaml` | `rtdetr-r18.yaml` |
| M1-100 | √ | × | × | `M1-100-c2f-lglb.yaml` | `rtdetr-C2f-LGLB.yaml` |
| M1-010 | × | √ | × | `M1-010-rfpn.yaml` | `rtdetr-RFPN.yaml` |
| M1-001 | × | × | √ | `M1-001-lrsa.yaml` | `rtdetr-AIFI-LRSA.yaml` |
| M1-111 | √ | √ | √ | `M1-111-full.yaml` | `improve/improve-method1.yaml` |

口径说明：

- **A=C2f_LGLB**：0718 论文的实现不是“在 R18 上只换一个 Bottleneck”，而是采用论文的轻量 C2f 主干（阶段4、阶段5 使用 C2f_LGLB），整体替换 R18 主干。这与论文表3中单独引入 A 后参数量 19.9M→15.0M 的现象一致，因此 M1-100 使用仓库已有的 `rtdetr-C2f-LGLB.yaml`。
- **B=RFPN**：自顶向下用 SNI 上采样，自底向上用 GSConvE 下采样；M1-010 在 R18 主干的 AIFI 基础上换颈部。
- **C=LRSA-AIFI**：用 `TransformerEncoderLayer_LRSA` 替换 AIFI；M1-001 保持 R18 主干与标准 FPN。
- 完整方法1 = M1-111 = A+B+C，与 `improve-method1.yaml` 原始结构一致，仅 `nc: 7→4`。

---

## 4. 统一实验设置

### 4.1 0718 论文与本地实际参数

| 参数 | 0718 论文 | 本地实际 | 说明 |
|---|---|---|---|
| epochs | 220 | 220 | |
| imgsz | 640×640 | 640 | 方法1只按 640 准备 |
| batch | 32 | **最终 16** | AuToDL_3 实测：32 时 3 组 OOM，24 冒烟余量过小；5 组统一 16 |
| optimizer | AdamW | AdamW | |
| lr0 | 0.0001 | 0.0001 | |
| weight_decay | 0.0001 | 0.0001 | |
| seed | 未说明 | 0 | 全组一致 |
| AMP | 未说明 | False | RT-DETR AMP 易 NaN |
| patience | 未说明 | 0 | 不早停 |
| deterministic | 未说明 | True | 默认 |
| workers | 未说明 | **最终 4** | AuToDL_3 最终统一值；5 组一致 |
| 预训练 | 未说明 | 无 | 从零训练，不调用 `model.load()` |
| fraction | 1.0 | 1.0 | 正式训练用全量 |
| 在线增强 | 未说明 | 框架默认，全组一致 | 见 4.2 |

本地框架 `ultralytics/cfg/default.yaml` 已经是论文口径：`optimizer: AdamW`、`lr0: 0.0001`、
`weight_decay: 0.0001`、`seed: 0`、`amp: False`、`patience: 0`。为避免依赖隐式默认值，
`train.py` 已补充显式参数入口：`--optimizer --lr0 --weight-decay --seed --patience --amp/--no-amp
--deterministic/--no-deterministic --fraction`。

> 训练日志里的 `pretrained=True` 是 Ultralytics 的默认参数打印；`train.py` 先 `RTDETR(model_yaml)`
> 构建随机初始化模型，`RTDETRTrainer.setup_model` 对已构建的 `nn.Module` 直接返回，不会下载/加载
> 预训练权重，因此所有组都是从零训练。

### 4.2 在线增强（所有组完全一致）

`default.yaml`：`hsv_h=0.015, hsv_s=0.7, hsv_v=0.4, degrees=0.0, translate=0.1, scale=0.5,
shear=0.0, perspective=0.0, flipud=0.0, fliplr=0.5, mosaic=0.0, mixup=0.0, copy_paste=0.0,
close_mosaic=0`。RT-DETR 训练集不做矩形（rect=False），验证不做增强。

> 注意：数据集2已离线做四向镜像（h/v/d），再叠加在线 `fliplr=0.5`/HSV/平移/缩放；所有组口径相同，
> 但分布与论文原 9 类数据集不同，绝对精度不可直接与论文表3对齐。

### 4.3 训练轮次与 warmup

本地 `trainer.py` 把 `warmup_epochs` 当作 **迭代数** 使用（`nw = self.args.warmup_epochs`），
`default.yaml` 设为 2000；`warmup_momentum=0.8`；显式 `optimizer=AdamW` 时
`warmup_bias_lr=0.1`（只有 `optimizer=auto` 才会被自动置 0）；`lrf=1.0`（线性衰减到 1e-4）；
`momentum=0.9`。所有组一致。

---

## 5. 环境、模型构建与预实验

### 5.1 实验环境

| 项 | 本地 | 0718 论文 |
|---|---|---|
| OS | Ubuntu 22.04.5 | Ubuntu 22.04 |
| Python | 3.10.22 | 3.10 |
| PyTorch | 2.1.0+cu121 | 2.1.0 + CUDA 12.1 |
| torchvision | 0.16.0+cu121 | — |
| Ultralytics | 8.0.201（仓库魔改版） | — |
| GPU | NVIDIA RTX 2060 **6 GB** | RTX 4090D 24 GB |
| CPU | AMD Ryzen 7 4800H（16 线程） | Xeon Platinum 9754C 15 vCPU |
| RAM | 14 GB，**swap 0** | — |

> **正式训练服务器**：NVIDIA RTX 4090D 24 GB、16 核 CPU、80 GB 内存。
> AuToDL_3 最终统一值：**batch=16、workers=4**。32 时 3 组 OOM，24 冒烟峰值
> 23.6G/24.5G 余量过小，因此正式实验采用 16/4。
>
> 下表的 5.3 / 5.4 是 6 GB 笔记本上的预实验记录（batch=4、workers=1），只用于验证
> forward/backward 与训练链路，不作为 4090D 的最终参数。笔记本 14 GiB/0 swap 下
> `workers=2` 会触发 systemd-oomd；服务器 80 GB 内存不受此限制，但 worker 数仍以实测为准。

### 5.2 Params / GFLOPs@640

> 论文值来自 0718 表3（nc=9）；本地为 nc=4，类别头略小。

| 编号 | 本地 Params | 本地 GFLOPs | 论文 Params | 论文 GFLOPs | 结论 |
|---|---:|---:|---:|---:|---|
| M1-000 | 19,876,896（19.88 M） | 56.95 | 19.9 M | 57.0 | 对齐 |
| M1-100 | 15,033,728（15.03 M） | 51.56 | 15.0 M | 51.6 | 对齐 |
| M1-010 | 19,584,032（19.58 M） | 56.37 | 19.6 M | 56.4 | 对齐 |
| M1-001 | 19,886,880（19.89 M） | 57.08 | 19.9 M | 57.1 | 对齐 |
| M1-111 | 14,750,848（14.75 M） | 51.11 | 14.7 M | 51.1 | 对齐 |

> 统计口径：`model.fuse()` 后由 `model_info` / thop 统计，与 `tools/get_all_yaml_param_and_flops.py`、`val.py` 一致。
> 5 组与 0718 表3 的 Params/GFLOPs 在四舍五入误差内完全对齐，说明 4 类版本没有改变网络结构。

### 5.3 640 forward / backward 与显存

> 以下为 **6 GB 笔记本预实验（历史）**，只验证链路。4090D 的最终 batch/workers
> 必须用 `bash configs/experiments/server_check.sh` 实测，并写入 `server.env`。
> 服务器七组检查脚本：`scripts/check_formal_models.py`。

检查脚本：`scripts/check_method1_epri.py`（校验 4 类、解码器参数、Params/GFLOPs、640 forward、
loss backward、有限性与峰值显存）。

| batch | M1-000 峰值 | M1-111 峰值 | 结论 |
|---:|---:|---:|---|
| 32 | 未测 | 未测 | 8/16 已 OOM，32 不可能 |
| 16 | **OOM** | 未测（8 已 OOM） | 不可行 |
| 8 | 4.868 GB | **OOM** | 不可行（基线也只剩 0.7 GB） |
| 6 | 3.682 GB | 5.332 GB | 不采用（完整方法只剩 0.27 GB） |
| 4 | 2.494 GB | 3.701 GB | 笔记本采用（5 组峰值 ≤ 3.70 GB）；4090D 需重测 |

batch=4 时 5 组全部通过 640 forward + backward + AdamW step，loss/梯度均为有限值：

| 编号 | 峰值显存 | loss（teacher-forced 合成 batch，仅检查有限性） |
|---|---:|---:|
| M1-000 | 2.494 GB | 210.45 |
| M1-100 | 3.699 GB | 174.18 |
| M1-010 | 2.783 GB | 186.20 |
| M1-001 | 2.849 GB | 176.70 |
| M1-111 | 3.701 GB | 182.88 |

**笔记本预实验 batch：4**。AuToDL_3 正式训练最终 **batch=16、workers=4**；
5 组必须使用同一组值。

### 5.4 冒烟测试

笔记本预实验：对基线与完整方法1各跑 1 epoch、`batch=4`、`workers=1`、全量 train
（300 iters，约 2.5 min）。服务器冒烟命令见 `server_check.sh --smoke`。
注意：本框架 `fraction` 只作用于分类数据集，不缩短检测训练集，因此冒烟测试用 1 epoch 控制时长。

| 编号 | 结果 | 说明 |
|---|---|---|
| M1-000 | 训练+验证完成，退出码 0 | giou/cls/l1 = 1.1515 / 0.7176 / 0.8325；val mAP50=0.0055、mAP50-95=0.0011；best.pt 77 MB（含优化器） |
| M1-111 | 训练+验证完成，退出码 0 | giou/cls/l1 = 1.1629 / 0.7177 / 0.8438；val mAP50=0.0122、mAP50-95=0.0027；best.pt 58 MB |

> 冒烟测试只验证“能跑通、无 NaN、能出指标”，1 epoch 且 warmup=2000 iterations 时指标必然接近 0，
> 不能用于性能判断。正式训练 220 epochs 后才会脱离 warmup。

验收点：训练/验证正常结束、loss 无 NaN、`weights/best.pt` 生成、`val.py` 能输出
P/R/F1/mAP50/mAP75/mAP50-95 与 broken/flash 逐类及 defect 宏平均。

补充：已用 M1-000 smoke 权重跑 `val.py --split test`（88 张）验证最终评价链路，退出码 0；
逐类表正确显示 broken/flash/good/string 四类，`defect(宏平均)` 行正常输出。
`tools/get_FPS.py` 也在 M1-111 smoke 权重上跑通：RTX 2060、batch 1、640 输入，35.2 FPS（纯推理）。

---

## 6. 正式训练

### 6.1 单组命令模板

```bash
# 先做 dry-run：只检查 model/data/nc/构建，不训练
python train.py --formal --dry-run \
  --model configs/experiments/method1-epri/models/<MODEL>.yaml \
  --data  configs/datasets/EPRI_v11_mirror4.yaml \
  --batch <B> --workers <W>

# 正式训练（--formal 固定超参并要求显式 model/data/batch/workers）
python train.py --formal \
  --model configs/experiments/method1-epri/models/<MODEL>.yaml \
  --data  configs/datasets/EPRI_v11_mirror4.yaml \
  --epochs 220 --batch <B> --imgsz 640 --workers <W> --device 0 \
  --optimizer AdamW --lr0 0.0001 --weight-decay 0.0001 \
  --seed 0 --patience 0 --no-amp --deterministic --fraction 1.0 \
  --name <ID>
```

5 组替换关系：

| ID | `<MODEL>` | 输出 |
|---|---|---|
| M1-000 | `M1-000-rtdetr-r18.yaml` | `runs/train/M1-000/` |
| M1-100 | `M1-100-c2f-lglb.yaml` | `runs/train/M1-100/` |
| M1-010 | `M1-010-rfpn.yaml` | `runs/train/M1-010/` |
| M1-001 | `M1-001-lrsa.yaml` | `runs/train/M1-001/` |
| M1-111 | `M1-111-full.yaml` | `runs/train/M1-111/` |

### 6.2 批量训练

```bash
# batch/workers 从 configs/experiments/server.env 读取（服务器实测后填写）
bash configs/experiments/method1-epri/train_all.sh
```

脚本会逐组串行训练，并在 `runs/train/<ID>` 已存在时退出，避免覆盖。所有命令都显式传
`--model/--data`，不会误用默认 7 类 `insulator.yaml`。批量脚本会把 stdout 写到
`runs/logs/<ID>-<时间>.log`。

### 6.3 训练记录与中断续训

- 每次训练记录：`runs/train/<ID>/args.yaml`、`results.csv`、`results.png`、
  `confusion_matrix.png`、`train_batch*.jpg`、`val_batch*.jpg`、`weights/last.pt`、`weights/best.pt`。
- 中断续训：`python train.py --resume runs/train/<ID>/weights/last.pt --batch <B> --workers <W> --device 0`。
- 只有训练中断、尚未 `final_eval` 的 `last.pt` 带 optimizer/EMA/epoch，可续训；
  正常结束后 `final_eval` 会 `strip_optimizer`（epoch=-1、optimizer=None），`train.py`
  会直接拒绝这种 checkpoint。
- 本框架版本续训时若原 `runs/train/<ID>` 仍存在，会自动新建 `<ID>2`；可先把原目录改名，
  或使用新目录的权重。

---

## 7. 验证与评价

### 7.1 最终评价（test split，88 张）

```bash
python val.py \
  --weights runs/train/<ID>/weights/best.pt \
  --data configs/datasets/EPRI_v11_mirror4.yaml \
  --split test --batch <B> --imgsz 640 --workers <W> --name <ID>
```

`val.py` 会检查权重类别数与数据 `nc/names`，4 类/9 类误配会直接报错；EPRI 权重只能配
`EPRI_v11_mirror4.yaml`。

输出：

- `runs/val/<ID>/paper_data.txt`：整体 P/R/F1、mAP50、mAP75、mAP50-95；逐类（broken/flash/good/string）
  的 P/R/F1/mAP50/mAP75/mAP50-95；`defect(宏平均)`（`val.py` 的 defect_names 在本数据集只命中
  broken 与 flash，即两缺陷类宏平均）；Params、GFLOPs、FPS、权重文件大小。
- `runs/val/<ID>/confusion_matrix.png`、`val_batch*_pred.jpg`、`PR_curve.png`、`F1_curve.png` 等。
- 训练目录 `runs/train/<ID>/`：`results.csv/png`、`confusion_matrix.png`、`train_batch*.jpg`、
  `val_batch*.jpg`、`args.yaml`、`weights/best.pt`。

### 7.2 FPS

```bash
python tools/get_FPS.py --weights runs/train/<ID>/weights/best.pt \
  --batch 1 --imgs 640 640 --device 0
```

### 7.3 检测案例

```bash
python detect.py --weights runs/train/<ID>/weights/best.pt \
  --source datasets/EPRI_v11_mirror4/test/images --imgsz 640 --name <ID>
```

输出 `runs/detect/<ID>/`。

### 7.4 一键评价

```bash
bash configs/experiments/method1-epri/val_all.sh
```

依次完成 `val.py --split test`、FPS、检测案例；结果目录按 `<ID>` 分开。

---

## 8. 结果记录模板

> 正式训练完成后填写。所有组必须同一 batch、同一 split、同一 imgsz。

| 编号 | P | R | F1 | mAP50 | mAP75 | mAP50-95 | broken (P/R/F1/AP50) | flash (P/R/F1/AP50) | defect 宏平均 AP50 | Params | GFLOPs | FPS |
|---|---:|---:|---:|---:|---:|---:|---|---|---:|---:|---:|---:|
| M1-000 | | | | | | | | | | | | |
| M1-100 | | | | | | | | | | | | |
| M1-010 | | | | | | | | | | | | |
| M1-001 | | | | | | | | | | | | |
| M1-111 | | | | | | | | | | | | |

实验管理清单见 `configs/experiments/method1-epri/experiments.yaml`（模型路径、数据配置、超参、seed、输出目录）。

---

## 9. 风险与未决问题

1. **batch 最终 16**：AuToDL_3 上 32 有 3 组 OOM、24 冒烟余量过小，因此正式实验统一用 16。
   与论文 32 不同，优化动态不完全一致，绝对精度不可直接对齐。
2. **类别数不同**：论文 9 类，本数据集 4 类；Params/GFLOPs 与论文有少量类别头差异，比较时看相对变化。
3. **A 因素口径**：M1-100 是论文的轻量 C2f 主干整体替换 R18，不是单模块热插拔；论文表3 也按此口径。
4. **train/test 近似重复**：`img_296` 与 `img_23` 为同一照片，已保留并记录；test 指标可能略偏乐观。
5. **test 规模小**：88 张、broken 69 / flash 95 实例，逐类指标波动大，单 seed 不宜过度解读。
6. **离线镜像 + 在线增强**：两者叠加后训练分布与论文原数据集不同；5 组口径一致，只做组间比较。
7. **FPS 硬件相关**：RTX 2060 的 FPS 不能与论文 4090D 绝对值比较。
8. **正式训练未启动**：本阶段只完成配置、构建、显存/冒烟测试；第 8 节指标待正式训练后填写。
