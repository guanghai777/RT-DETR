# 方法二 · 三组主体实验

正式实验只包含 **M2-S1、M2-S2、M2-S3**，每组 220 epochs、一次正式训练。Neck 统一 RFPN，Decoder 统一原始 RTDETRDecoder。

## 结构

| ID | P2 | P3 | P4 | P5 | Encoder |
|---|---|---|---|---|---|
| M2-S1 | C2f | C2f_LSBlock | C2f_LGLB ×1 | C2f_LGLB ×3 | LRSA |
| M2-S2 | C2f | C2f_LSBlock | C2f_LGLB ×1 | C2f_LGLB ×3 | LRSA-DPB |
| M2-S3 | C2f_LSBlock | C2f_LSBlock | C2f_LGLB ×1 | C2f_LGLB ×3 | LRSA-DPB |

S1→S2 只比较 Encoder 的 DPB；S2→S3 只比较 P2 是否加入 LSBlock。三组 RFPN、Decoder、数据和训练配置不变。

## 服务器执行

仓库当前 configs/experiments/server.env 的历史起始设置是 batch=16、workers=4、device=0。新模型必须先预检；如果任何一组 OOM，应下调同一个 batch 后重新预检，不能分组使用不同 batch。

```bash
# 1) 检查 Triton、数据目录、模型结构及三组 640 forward/backward
python scripts/check_method2_models.py --batch 16 --device 0 \
  --json-out runs/server-check/method2-b16.json

# 2) 训练参数及三组 YAML dry-run，不会启动训练
python scripts/run_method2_series.py --dry-run

# 3) 正式队列：每组只训练一次，训练后立即分别评价 val/test
python -u scripts/run_method2_series.py --skip-preflight --preflight-json runs/server-check/method2-b16.json
```

若预检需统一改用 batch=8：

```bash
python scripts/check_method2_models.py --batch 8 --device 0
python scripts/run_method2_series.py --dry-run --batch 8
python -u scripts/run_method2_series.py --batch 8 --skip-preflight --preflight-json runs/server-check/method2-b8.json
```

队列从 configs/experiments/server.env 读取 BATCH/WORKERS/DEVICE，也接受命令行覆盖。预检 JSON 必须由同一服务器、同一 Git 提交和同一软件/GPU 环境生成；正式队列会自动核验。按2026-12-13起的后续实验约定，140轮及以前每20轮保存，140轮后每5轮保存，即 epoch20.pt……epoch140.pt、epoch145.pt、epoch150.pt……epoch220.pt；训练后归档 best.pt/last.pt 和全部23个阶段检查点，记录 SHA256，并从 results.csv 导出 milestones.csv。已完成三组原实验仍保留其真实的11份中间权重，不补造历史权重。随后运行 val.py --split val 和 val.py --split test。任何一步失败立即停止，已有产物不会被覆盖。

## 依赖提示

LSBlock 的 SKA 算子依赖 Triton CUDA kernel。已审计的 PyTorch 2.1.0+cu121 环境对应 Triton 2.1.0；服务器请以实际 PyTorch/CUDA 版本为准安装兼容 Triton。不要在未经核对时直接升级 PyTorch 或 Triton。
