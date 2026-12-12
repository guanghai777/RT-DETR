# 部署指南

适用于当前已包含魔改框架源码的仓库。`ultralytics/`、`setup.py`、`setup.cfg` 已入库，获取仓库后即可使用该版本源码。数据本体和权重单独准备，见[数据说明](../../datasets/README.md)与[权重说明](../../weights/README.md)。

## 1. 获取源码、环境与数据

获取仓库后，在项目根目录操作。使用项目已验证的 Python 环境；仓库依赖约束在 `requirements.txt`，方法二额外依赖说明在 `requirements-method2.txt`。不要用公开发行的 Ultralytics 包覆盖本项目源码。

```bash
conda create -n rtdetr python=3.10 -y
conda activate rtdetr
python -m pip install -r requirements.txt
# 仅在使用可选分析工具时安装
python -m pip install -r requirements-tools.txt
```

PyTorch/CUDA/Triton 必须与目标服务器匹配。`requirements-method2.txt` 的 Triton 固定版本只适用于其注明的 Python 3.10 / PyTorch 2.1.0+cu121 环境；其他环境按目标机版本核对，预检结果记录实际运行环境。

按相应数据集 README 准备 `datasets/<dataset>/`，使用仓库 `configs/datasets/` 下的 YAML。当前 M2 与方法一去 good 本机组使用 `EPRI_v11_mirror4_no_good`，3 类 broken / flash / string；历史 EPRI 四类与电力九类使用各自独立配置，不能互换。

```bash
python -c "import ultralytics; print(ultralytics.__file__)"
```

输出应指向本项目的 `ultralytics/__init__.py`。如缺少 einops、timm 等依赖，检查当前解释器及 requirements 安装结果。

## 2. 按实验方案预检和执行

方法二的结构矩阵、固定参数、环境预检、正式队列命令与归档要求统一维护在[三组主体方案](../plans/method2-epri-no-good.md)。先完成预检；正式训练仍遵守[该组执行约定](../../configs/experiments/method2-epri-no-good/AGENTS.md)中的用户确认要求。

方法一历史配置及对应结果从[文档导航](../README.md)进入。不要从旧部署文档或历史消融计划复制命令启动新实验，也不要直接依赖 `train.py` 的默认模型和数据。

## 3. 日志、结果与同步

目录与命名统一遵循[工程规范](../reference/project-layout.md)。保留原生训练输出；每轮打印一次使用：

```bash
python scripts/view_epoch_log.py <原始日志或队列status.json> --last 5 --follow
```

同步到本机时选择必要 CSV、args.yaml、曲线、命令、原生日志和报告。best.pt、last.pt 及已保存阶段检查点另行归档并核验 SHA256；不要镜像整个训练目录。训练正常结束后，按该组方案使用 best.pt、同数据集配置和输入尺寸完成 test 评价，分别保存 val 与 test 指标。

如果预检出现 OOM、CUDA/Triton 错误或环境不一致，保留 `runs/logs/` 中的原始错误；修复后重新对所有组使用统一 batch 预检。不会因某一组失败而单独改变该组的训练配置。
