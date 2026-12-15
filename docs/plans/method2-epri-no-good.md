# 方法二（M2）三组主体实验方案

> 版本：v2.0  
> 数据集：EPRI_v11_mirror4_no_good（broken / flash / string，3 类）  
> 实验状态：三组主体方案已确定；工程实现与服务器预检按本文件执行。  
> **实验范围：只做 M2-S1、M2-S2、M2-S3 三组，每组只进行一次 220 epoch 正式训练。** 不采用旧版 M2-001～M2-004 的 Neck 筛选，不使用 M2-005 编号，不设置 150→220 两阶段训练。

## 1. 研究定位与设计原则

方法二从方法一的 Backbone 与 Encoder 改进继续演化，重点探索高分辨率局部特征建模与全局交互的位置关系建模。

本轮只改变 **Backbone + Encoder**：

- Backbone：在方法一的 P4/P5 轻量化主干基础上，引入 LSBlock，研究其在 P3、P2 高分辨率阶段的作用。
- Encoder：以 LRSA 为基础；S1 使用原始 LRSA，S2/S3 在 LRSA 注意力计算中加入动态位置偏置 DPB。
- Neck：三组统一使用方法一 RFPN（SNI 上采样、RepC3 融合、GSConvE 下采样）。
- Decoder：三组统一使用原始 RTDETRDecoder，参数 [nc, 256, 300, 4, 8, 3]。
- 数据、训练超参数、输入尺寸、评价流程完全一致。

三组的设计关系：

1. **M2-S1 → M2-S2：** Backbone 完全相同，只将 LRSA 改为 LRSA-DPB，用于观察动态位置偏置的增量作用。
2. **M2-S2 → M2-S3：** Encoder 完全相同，只将 P2 的标准 C2f 替换为 C2f_LSBlock，用于观察进一步增强浅层局部建模的作用。
3. 三组均继承方法一的 P4/P5 C2f_LGLB 与 RFPN；M2-S1 还在 P3 引入 LSBlock，体现从方法一向方法二的主体延伸。

## 2. 三组模型结构

### 2.1 Backbone 结构矩阵

| 阶段 | 输出尺度 | 通道 | M2-S1 | M2-S2 | M2-S3 |
|---|---|---:|---|---|---|
| P2 | 1/4 | 128 | C2f | C2f | C2f_LSBlock |
| P3 | 1/8 | 256 | C2f_LSBlock | C2f_LSBlock | C2f_LSBlock |
| P4 | 1/16 | 384 | C2f_LGLB ×1 | C2f_LGLB ×1 | C2f_LGLB ×1 |
| P5 | 1/32 | 384 | C2f_LGLB ×3 | C2f_LGLB ×3 | C2f_LGLB ×3 |

### 2.2 Encoder、Neck 与 Decoder

| 部分 | M2-S1 | M2-S2 | M2-S3 |
|---|---|---|---|
| Encoder | TransformerEncoderLayer_LRSA | TransformerEncoderLayer_LRSA_DPB | TransformerEncoderLayer_LRSA_DPB |
| Query | LRSA 原始 16×16 自适应池化 | 同左 | 同左 |
| K/V | 11、8、6、4 四级自适应池化 | 同左 | 同左 |
| Neck | 方法一 RFPN | 方法一 RFPN | 方法一 RFPN |
| Decoder | 原始 RTDETRDecoder | 原始 RTDETRDecoder | 原始 RTDETRDecoder |

**注意：** M2-S3 的 P2 和 P3 都使用 C2f_LSBlock；P4 使用一个 C2f_LGLB；P5 使用三个 C2f_LGLB。P2 仍然不是检测头，不增加 Decoder 输入尺度，Decoder 仍只接收 P3/P4/P5。

模型 YAML：

- configs/experiments/method2-epri-no-good/models/M2-S1-lsblock-lrsa.yaml
- configs/experiments/method2-epri-no-good/models/M2-S2-lsblock-lrsa-dpb.yaml
- configs/experiments/method2-epri-no-good/models/M2-S3-p2-p3-lsblock-lrsa-dpb.yaml

## 3. LRSA-DPB 的实现定义

### 3.1 不直接替换 LRSA

DPB 不是独立替代 LRSA 的注意力模块。本轮实现采用：

\[
\operatorname{Attn}(Q,K,V)=
\operatorname{Softmax}\left(\frac{QK^T}{\sqrt{d}}+B_{DPB}\right)V
\]

LRSA 原有的 Q/K/V 投影、多尺度自适应平均池化、池化后深度卷积、LayerNorm、输出投影和双线性恢复全部保留。DPB 只在 Softmax 前为注意力 logits 增加位置偏置。

### 3.2 动态位置偏置坐标

对于 640×640 输入，P5 经 1×1 投影后的 Encoder 输入为 20×20：

- Query：自适应池化到 16×16，共 256 个 token。
- Key/Value：分别池化到 11×11、8×8、6×6、4×4，共 121+64+36+16=237 个 token。
- 注意力 logits：[B, 8, 256, 237]。
- DPB：[1, 8, 256, 237]。

不能复用原始 DPB_Attention 的固定 20×20 自注意力索引。LRSA 的 Q 与 K/V token 来自不同分辨率的 AdaptiveAvgPool2d，必须按每个自适应池化 bin 的真实空间中心计算相对坐标。

对输入特征轴长度 L、池化输出长度 S，第 i 个池化 bin 的边界为：

\[
start_i=\lfloor iL/S\rfloor,\qquad
end_i=\lceil (i+1)L/S\rceil
\]

其中心坐标为：

\[
c_i=(start_i+end_i-1)/2
\]

分别构建 Query 坐标与四级 K/V 坐标，按 LRSA 实际拼接顺序组成相对坐标矩阵，再交给仓库已有 DynamicPosBias MLP 生成 8 个注意力头的位置偏置。非正方形特征图也按 LRSA 原有长宽比规则生成池化尺寸。

### 3.3 实现边界

- 新增 LRSA_DPB 和 TransformerEncoderLayer_LRSA_DPB。
- 不修改原有 LRSA 和 TransformerEncoderLayer_LRSA 的计算逻辑，保证方法一不受影响。
- 将新 Encoder 加入 transformer.py 的 __all__，并加入 tasks.py::parse_model 的 Encoder 分支。
- DPB 位置偏置由当前输入尺寸动态生成，不固定 20×20；其 token 数必须与 LRSA 的 Query/K/V 序列一致。
- 对 640 输入，单元检查必须得到 Query=256、K/V=237、Bias=[1,8,256,237]。

## 4. 数据集与评价口径

数据配置：configs/datasets/EPRI_v11_mirror4_no_good.yaml

| Split | 图像数 | 实例数 |
|---|---:|---:|
| Train | 1,200 | 3,952 |
| Val | 100 | 399 |
| Test | 88 | 273 |

类别顺序固定为 broken、flash、string。其中 broken、flash 为缺陷类，string 为非缺陷类。保留现有图片、标签和划分，不重新划分、不增加数据增强、不修改标注。

报告指标：

- 总体 P、R、F1、mAP50、mAP75、mAP50-95。
- broken、flash、string 逐类 P/R/F1、AP50、AP75、AP50-95。
- 缺陷类宏平均（broken + flash）。
- Params、GFLOPs@640、FPS、模型大小、显存占用。

数据质量说明：该派生数据沿用 EPRI_v11_mirror4 的原始 split。既有审计记录过跨 split 同照片/同场景风险；本轮为保持与已完成 M1 结果的对应关系，不擅自修改 split。若该风险在 no_good 派生版仍存在，test 结果只能作为当前数据版本上的对照，不能宣称严格独立的泛化性能。

## 5. 统一训练参数

正式训练在服务器执行。仓库现有 configs/experiments/server.env 记录的服务器起始设置为 AuToDL_3、RTX 4090D 24GB、16 核 CPU、80GB RAM，BATCH=16、WORKERS=4、DEVICE=0。这是历史服务器配置；**本轮三组必须先用新模型做 forward/backward 预检，确认后统一冻结 batch/workers，不允许每组使用不同 batch。**

| 参数 | 设置 |
|---|---:|
| Epochs | 220（每组只训练一次） |
| imgsz | 640 |
| Batch | 默认读取 server.env：16；预检不通过则三组统一下调 |
| Workers | 默认读取 server.env：4；按服务器实际环境核验 |
| Device | 0 |
| Optimizer | AdamW |
| lr0 | 0.0001 |
| weight_decay | 0.0001 |
| lrf | 1.0 |
| momentum | 0.9 |
| warmup | 2000 iterations |
| warmup_momentum | 0.8 |
| warmup_bias_lr | 0.1 |
| cos_lr | False（线性调度） |
| seed | 0 |
| patience | 0 |
| AMP | False |
| deterministic | True |
| fraction | 1.0 |
| close_mosaic | 0 |
| save_period | 20（140轮及以前每20轮；140轮后每5轮，按实际完成轮次保存） |
| 初始化 | 从 YAML 随机初始化，不加载预训练权重 |

在线增强沿用仓库 ultralytics/cfg/default.yaml，三组完全一致。不得为了某一组单独调参。

**不进行 150 轮筛选，不进行第二轮续训，不额外增加一轮正式训练。** 每组 220 epochs 完成后，以该组训练过程中由 val 选出的 best.pt 分别评价 val/test；test 不参与选权重或调参。

## 6. 服务器执行流程

### 6.1 环境要求

LSBlock 内部的 SKA 使用 Triton 自定义 CUDA 前后向算子，服务器必须具备与 PyTorch/CUDA 兼容的 Triton。当前已审计运行环境记录为 Python 3.10、PyTorch 2.1.0+cu121、Triton 2.1.0、timm 1.0.31；服务器实际版本由预检脚本记录，不假设一定相同。

### 6.2 预检（不启动训练）

在仓库根目录、激活正式训练环境后：

```bash
# 1. 三组模型构建 + 640 synthetic forward/backward + AdamW step
python scripts/check_method2_models.py --batch 16 --device 0 \
  --json-out runs/server-check/method2-b16.json

# 2. train.py formal 参数、模型和数据 YAML dry-run（不训练）
python scripts/run_method2_series.py --dry-run
```

预检需确认：

1. 数据 YAML 为 3 类，train/val/test 目录均存在，图像数量为 1200/100/88。
2. 三组 YAML 均能正确构建。
3. P2/P3/P4/P5 模块位置与本方案一致，P5 的 C2f_LGLB 重复数为 3。
4. S1 Encoder 是 LRSA；S2/S3 Encoder 是 LRSA-DPB。
5. 三组均使用 RFPN 和原始 RTDETRDecoder。
6. 640 输入 forward、loss、backward、梯度有限性和 AdamW step 全部通过。
7. 若任一组 OOM 或失败，先统一调整 batch，再对三组重新预检；不得单独降低某组 batch。

该预检只做模型单步计算，不跑 1 epoch 冒烟训练，不构成额外正式实验。预检 JSON 需在正式训练服务器、当前 Git 提交和当前 Python/PyTorch/CUDA/Triton/timm/GPU 环境下生成；队列会核验提交号、运行环境、batch 和 device，避免误用本机或旧提交的预检结果。

### 6.3 正式训练与评价

预检通过后执行：

```bash
python -u scripts/run_method2_series.py --skip-preflight --preflight-json runs/server-check/method2-b16.json
```

脚本按 M2-S1 → M2-S2 → M2-S3 串行执行。每组依次完成：

1. 220 epoch 正式训练，按实际完成轮次保存 epoch20.pt、40、60、80、100、120、140，再保存 epoch145.pt、150……220（每5轮）；
2. 检查 best.pt、last.pt 和23个阶段检查点，共25份权重；
3. 归档 best.pt、last.pt、23个阶段检查点并记录 SHA256，同时从 results.csv 导出对应轮次的 milestones.csv；
4. 使用 best.pt 独立评价 val；
5. 使用同一个 best.pt 独立评价 test；
6. 核验评价结果后才启动下一组。

任何训练或评价步骤失败，队列立即停止并保留现场，不跳过实验、不覆盖已有目录。脚本会拒绝覆盖已存在的训练目录、评价目录、权重归档目录或同名队列日志目录。

若服务器预检 batch=16 不通过，可在命令行显式覆盖，例如：

```bash
python scripts/check_method2_models.py --batch 8 --device 0 \
  --json-out runs/server-check/method2-b8.json
python scripts/run_method2_series.py --dry-run --batch 8
python -u scripts/run_method2_series.py --batch 8 --skip-preflight --preflight-json runs/server-check/method2-b8.json
```

最终 batch/workers 必须三组一致，并写入实验记录。

## 7. 结果归档

自2026-12-13起，后续实验使用上述140轮前每20轮、之后每5轮的保存规则。已完成的原M2三组各自只实际保存11份阶段权重，历史归档保持原样；不能补造或按新规则追溯要求它们存在25份文件。方法二三组及最新同配置基线对照统一见[方法二报告](../reports/method2-epri-no-good-analysis.md)，本机方法一及基线详细记录见[方法一报告](../reports/method1-epri-no-good-analysis.md)。

训练产物不提交 Git：

- 训练：runs/train/<run-name>/
- 验证：runs/val/<run-name>-best-val/
- 测试：runs/val/<run-name>-best-test/
- 权重：weights/EPRI_v11_mirror4_no_good/<run-name>/
- 日志与队列状态：runs/logs/method2-epri-no-good-b<batch>-server/

每组至少保留：

- args.yaml、results.csv、原始训练日志。
- best.pt、last.pt、第20、40……140轮及第145、150……220轮权重，共25份文件及 SHA256。
- 完整 results.csv 与上述23个实际完成轮次的 milestones.csv，核对 checkpoint epoch+1。
- val/test 的 paper_data.txt、混淆矩阵、PR 曲线及验证器原生输出。
- archive.json：模型 YAML、数据 YAML、训练配置、服务器环境、权重哈希、评价目录和日志路径。

三组训练完成后再汇总对比。M2-S1 与 S2 用于观察 DPB 的影响；S2 与 S3 用于观察 P2 LSBlock 的影响。不可把 S1 与 S3 的差异单独归因于某一个模块，因为两者同时存在 Encoder 与 P2 Backbone 的差异。

## 8. 代码文件清单

| 文件 | 作用 |
|---|---|
| ultralytics/nn/extra_modules/transformer.py | LRSA_DPB 与新 Encoder 实现 |
| ultralytics/nn/tasks.py | parse_model 注册 |
| configs/experiments/method2-epri-no-good/models/ | 三组模型 YAML |
| configs/experiments/method2-epri-no-good/experiments.yaml | 三组结构和统一训练配置 |
| scripts/check_method2_models.py | 结构、位置偏置维度、forward/backward 预检 |
| scripts/run_method2_series.py | 服务器三组正式训练、val/test、归档队列 |
| configs/experiments/method2-epri-no-good/AGENTS.md | Codex 执行和验收指令 |
