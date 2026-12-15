# 方法1 · EPRI_v11_mirror4_no_good · 本机五组

顺序固定为 `M1-000 → M1-111 → M1-100 → M1-010 → M1-001`，每组完成训练、权重归档和 best.pt 的 val/test 独立评价后才进入下一组；任一阶段失败则停止并记录状态。

模型来自 `../method1-epri/models/`，仅将 `nc` 改为 3；类别顺序为 broken、flash、string。数据配置为 `configs/datasets/EPRI_v11_mirror4_no_good.yaml`，使用其原 train/valid/test 划分。

本机固定参数：220 epochs、imgsz=640、batch=4、workers=1、device=0、seed=0、AdamW、lr0=1e-4、weight_decay=1e-4、AMP off、patience=0，其他参数执行 `train.py --formal` 原有约定。从零训练，每轮验证，保留原生日志及 ETA。

```bash
# 必须使用 rtdetr 环境；如系统 NVIDIA 用户态库与内核不匹配，沿用已验证的进程级库路径。
export LD_LIBRARY_PATH=/home/pan/.cache/rtdetr-nvidia-595.91.07/extracted/usr/lib/x86_64-linux-gnu${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
/home/pan/miniconda3/envs/rtdetr/bin/python scripts/run_epri_no_good_series.py --dry-run
/home/pan/miniconda3/envs/rtdetr/bin/python -u scripts/run_epri_no_good_series.py

# 每轮打印一个原生完整块，按队列状态自动切换实验
/home/pan/miniconda3/envs/rtdetr/bin/python scripts/view_epoch_log.py \
  runs/logs/epri-no-good-method1-local-20261210/status.json --last 5 --follow
```

- 训练输出：`runs/train/<M1-ID>-EPRI_v11_mirror4_no_good-b4-local/`。
- 队列状态、各阶段命令和日志：`runs/logs/epri-no-good-method1-local-20261210/`。
- 本次按用户要求取消每20轮权重和指标归档；保留完整原生 results.csv。训练结束后仅将 best/last 另存到 `weights/EPRI_v11_mirror4_no_good/`，记录并核验 SHA256。
- best.pt 使用同一数据配置、640 输入分别重评 val 和 test，保存 JSON、CSV、原生指标表及曲线。
- 报告：`docs/reports/method1-epri-no-good-analysis.md`；val/test 表格及 CSV 独立，增益相对本机同配置 M1-000-local。

此脚本拒绝覆盖已有训练、队列状态、评价目录或归档文件。中断后保留现场，使用 `--continue-queue` 从未剥离优化器的 last.pt 恢复模型、优化器、EMA 和 epoch，原始日志追加保留。
