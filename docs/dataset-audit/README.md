# 数据集审查轻量结果

本目录保留数据质量报告、逐项复核证据与可入库的轻量统计；大体量原始输出在 `runs/dataset-audit/`，不入库。

## 文件

| 文件 | 内容 |
| --- | --- |
| `overview.json` | 三数据集联合审查总览 |
| `insulator-5cls-summary.json` | 5 类数据集逐 split / 逐类别统计 |
| `power-defects-9cls-summary.json` | 9 类数据集统计 |
| `EPRI_v11-summary.json` | EPRI 4 类数据集统计 |
| `class-distribution.csv` | 三数据集 × split × 类别实例数/图像数 |
| `scale-summary.csv` | 640 stretch 下的整体 S/M/L 与中位边长 |
| `class-scale-summary.csv` | 逐类别尺度分位数、长宽比、S/M/L |
| `feature-projection.csv` | P2–P5 几何投影（<1/<2/<4 特征单元比例） |
| `parent-child-summary.csv` | 父子框包含率、R 分位数、每串缺陷数 |
| `parent-child-cooccurrence.csv` | 父/子目标图像级共现 |
| `cooccurrence-summary.csv` | 图像级类别组合 |
| `duplicate-summary.csv` | 完全/近似重复候选总量 |
| `duplicate-split-matrix.csv` | 数据集内部 split 间重复候选 |
| `duplicate-cross-dataset.csv` | 跨数据集重复候选 |
| `duplicate-class-impact.csv` | 重复候选影响的类别 |
| `duplicate-clusters.csv` | 重复候选簇（近似簇是候选，不是确认重复） |
| `duplicate-analysis.json` | 重复分析汇总（含簇统计） |
| `annotation-review.md` | 标注抽样目视复核记录 |
| `EPRI_v11_mirror4-report.json` | EPRI v11 四倍镜像增强数据集统计与校验 |
| `EPRI_v11_mirror4-quality-audit-2026-12-06.md` | 当前 mirror4 全量质量审计、官方 403 实例差异、88 张测试图视觉复核与泄漏证据 |
| `EPRI_v11_mirror4-quality-summary-2026-12-06.json` | 本轮类别计数、配置、重复候选及审计结论摘要 |
| `EPRI_v11_mirror4-visual-findings-2026-12-06.json` | 助手视觉发现与证据等级，全部疑似项仅标记，不改标签 |
| `IDID_v6i-split-leakage.md` | IDID_v6i 跨 split 同图/同场景泄漏分析 |
| `IDID_v6i-cross-split-duplicates.csv` | IDID_v6i 逐文件重复对照（同图 + 同场景） |
| `IDID_v6i-valid-clean.txt` | IDID_v6i 无泄漏 valid 清单（82 张） |
| [多数据集质量报告](multi-dataset-quality-2026-11-29.md) | 2026-11-29 三数据集审查，保留原始审计范围 |
| [绝缘子标签问题与对齐](insulator-label-alignment.md) | 标签修复与派生方案依据 |

## 复现命令

2026年12月6日 mirror4 完整审计入口：
[`EPRI_v11_mirror4-quality-audit-2026-12-06.md`](EPRI_v11_mirror4-quality-audit-2026-12-06.md)。
全部测试图册与 CSV 保存在
[`runs/dataset-audit/EPRI_v11_mirror4_2026-12-06/index.html`](../../runs/dataset-audit/EPRI_v11_mirror4_2026-12-06/index.html)。
本轮含 88 张测试图逐图视觉复核、原图与带框图、109 个整串局部，
以及 39 个问题或泄漏关联文件清单；完整复现命令见报告。

环境：`/home/pan/miniconda3/envs/mujoco310/bin/python`（Pillow、PyYAML、NumPy、Matplotlib；不含 ultralytics/timm/einops）。

```bash
# 5 类独立审查
python scripts/audit_dataset.py \
  datasets/insulator-5cls-fixed/data.yaml \
  --imgsz 640 --resize stretch --threshold 4 --samples 20 \
  --full-class Glass_Loss --output runs/dataset-audit/insulator-5cls

# 三数据集联合审查
python scripts/audit_dataset.py \
  datasets/insulator-5cls-fixed/data.yaml \
  configs/datasets/power-defects-9cls.yaml \
  configs/datasets/EPRI_v11.yaml \
  --imgsz 640 --resize stretch --threshold 4 --samples 20 \
  --full-class Glass_Loss --output runs/dataset-audit/all

# 重复对/簇分析 + 并排对比图
python scripts/analyze_duplicate_report.py \
  runs/dataset-audit/all/duplicates.csv \
  --objects runs/dataset-audit/all/objects.csv \
  --output runs/dataset-audit/all/analysis

# 类别/尺度/特征层图表
python scripts/analyze_dataset_audit.py \
  --audit runs/dataset-audit/all \
  --output runs/dataset-audit/analysis \
  --figures runs/dataset-audit/figures

# 父子框统计
python scripts/analyze_parent_child.py \
  datasets/insulator-5cls-fixed/data.yaml \
  configs/datasets/power-defects-9cls.yaml \
  configs/datasets/EPRI_v11.yaml \
  --output runs/dataset-audit/analysis/parent-child
```

## 注意事项

- 近似 dHash 重复只是候选，不能当作真实重复或直接删除。
- `objects.csv`、`duplicates.csv`、抽样图和并排对比图体积较大，保留在 `runs/`，不提交 Git。
- 本轮没有训练模型，也没有修改原始数据集、split 或标注。
- IDID 的膨胀来自镜像扩展：`IDID_V1.2` 每张原图有 h/v/d 三个镜像副本，
  `IDID_v6i` 的 train 再为每个镜像生成拼接/遮挡版本。统计图像数时必须
  按场景去重，不能直接使用文件数。
