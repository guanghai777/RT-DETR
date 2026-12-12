# 方法二 · EPRI_v11_mirror4_no_good · 服务器正式实验

## 1. 固定实验结构

| ID | P2 | P3 | P4 | P5 | Encoder |
|---|---|---|---|---|---|
| M2-S1 | C2f | C2f_LSBlock | C2f_LGLB | C2f_LGLB × 3 | LRSA |
| M2-S2 | C2f | C2f_LSBlock | C2f_LGLB | C2f_LGLB × 3 | LRSA-DPB |
| M2-S3 | C2f_LSBlock | C2f_LSBlock | C2f_LGLB | C2f_LGLB × 3 | LRSA-DPB |

三组统一使用方法一 RFPN（SNI 上采样、GSConvE 下采样）和原始 RTDETRDecoder。除表中主体差异外，不更改其他结构。

## 2. 数据集

- 配置：`configs/datasets/EPRI_v11_mirror4_no_good.yaml`
- 类别顺序：broken、flash、string
- Train / Val / Test：1200 / 100 / 88
- 保留已确定的数据图片、标签和划分，不在本实验中重新清洗或划分。

## 3. 正式训练配置

| 参数 | 设置 |
|---|---:|
| Epochs | 220 |
| Image size | 640 |
| Batch | 16（服务器既有配置；先完成下方 preflight） |
| Workers | 由服务器 CPU/内存实测确定，三组保持一致 |
| Optimizer | AdamW |
| lr0 | 0.0001 |
| weight_decay | 0.0001 |
| lrf | 1.0 |
| momentum | 0.9 |
| warmup iterations | 2000 |
| warmup_momentum | 0.8 |
| warmup_bias_lr | 0.1 |
| cos_lr | false |
| seed | 0 |
| AMP | false |
| deterministic | true |
| patience | 0 |
| close_mosaic | 0 |
| Mosaic / MixUp / Copy-Paste | 0 / 0 / 0 |
| pretrained | YAML 建模，从头初始化 |

如果 Batch=16 在任意一组出现 OOM，先停止正式训练；应选择三组都能稳定完成 forward/backward 的共同 Batch，再统一重跑 preflight。不要只降低某一组的 Batch。

## 4. 服务器预检（必须先执行）

在项目根目录、激活实际训练环境后：

```bash
python scripts/check_method2_models.py --batch 16 --device 0
```

该脚本会依次检查：
1. LRSA-DPB 独立模块的 20×20 输入前向、反向与有限值；
2. 三组 YAML 能否构建；
3. 三组 640×640、Batch=16 的完整 RT-DETR 前向、损失、反向和 AdamW 更新；
4. 记录参数量、loss、峰值显存到 `runs/method2-preflight/results.json`。

三组都显示 `status=ok` 才进入正式训练。若仅需先检查 YAML/模型构建，可执行 `--no-backward`，但这不能替代完整预检。

## 5. 正式训练命令

先根据服务器实测确定统一的 WORKERS 值。以下命令中的 `<WORKERS>` 必须替换为实际整数，不能原样执行。

```bash
# M2-S1
python train.py --formal \
  --model configs/experiments/method2-epri-no-good/models/M2-S1-lrsa.yaml \
  --data configs/datasets/EPRI_v11_mirror4_no_good.yaml \
  --epochs 220 --imgsz 640 --batch 16 --workers <WORKERS> --device 0 \
  --name M2-S1-EPRI_v11_mirror4_no_good-b16-server

# M2-S2
python train.py --formal \
  --model configs/experiments/method2-epri-no-good/models/M2-S2-lrsa-dpb.yaml \
  --data configs/datasets/EPRI_v11_mirror4_no_good.yaml \
  --epochs 220 --imgsz 640 --batch 16 --workers <WORKERS> --device 0 \
  --name M2-S2-EPRI_v11_mirror4_no_good-b16-server

# M2-S3
python train.py --formal \
  --model configs/experiments/method2-epri-no-good/models/M2-S3-p2-lsblock-lrsa-dpb.yaml \
  --data configs/datasets/EPRI_v11_mirror4_no_good.yaml \
  --epochs 220 --imgsz 640 --batch 16 --workers <WORKERS> --device 0 \
  --name M2-S3-EPRI_v11_mirror4_no_good-b16-server
```

三组依次训练，每组完成后再开始下一组。训练输出保存在 `runs/train/<name>/`。训练期间不要覆盖已有目录。

## 6. 验收及评价

- 三组必须使用同一数据配置、划分、输入尺寸、Batch、Workers、优化器和训练超参。
- 每组训练后使用对应 `best.pt` 分别评价 val 和 test；test 不参与训练过程中的模型选择。
- 记录 overall P/R/F1、mAP50、mAP75、mAP50-95；broken、flash 两个缺陷类别的独立指标；Params、GFLOPs、FPS。
- 记录 GPU 型号、显存、驱动/CUDA、PyTorch、Python、timm、Triton 版本，以及完整命令和训练日志。
- 不得将本机 Batch=4 结果与服务器 Batch=16 结果直接作为严格同条件对比。

## 7. LRSA-DPB 实现说明

新增 `ultralytics/nn/extra_modules/method2_lrsa_dpb.py`。LRSA 的 Query 池化、四尺度 K/V 池化、投影和 FFN 路径保持不变；仅在注意力 logits 上增加动态位置偏置。

DPB 使用 Query 的 16×16 自适应池化网格和 K/V 的 11×11、8×8、6×6、4×4 网格的实际池化 bin 中心坐标。偏移量以输入特征图网格单位表示，因此不依赖固定 20×20 的相对位置索引；非正方形特征图也会按实际池化形状计算。

注意：此为本项目的 LRSA-DPB 适配实现，不宣称直接复刻原始 DPB_Attention；正式训练前必须通过服务器预检并保存结果。
