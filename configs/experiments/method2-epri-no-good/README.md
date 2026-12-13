# 方法二 · 三组主体实验配置

本目录包含 `M2-S1`、`M2-S2`、`M2-S3` 的模型 YAML、`experiments.yaml` 与 [Codex 执行约定](AGENTS.md)。数据为 `EPRI_v11_mirror4_no_good` 三分类；三组 Neck 统一 RFPN，Decoder 统一原始 RTDETRDecoder。

结构矩阵、固定参数、环境依赖、预检命令、正式队列流程与权重归档统一见[方法二三组主体方案](../../../docs/plans/method2-epri-no-good.md)。本目录说明不再维护一份重复方案。

执行入口是 `scripts/run_method2_series.py`，预检入口是 `scripts/check_method2_models.py`。正式训练前按方案完成全部三组预检，并遵守 AGENTS.md 中的用户确认要求。

后续实验的检查点规则已更新：140轮及以前每20轮、之后每5轮保存；220轮共23份阶段权重，另保留best/last。详细执行与历史归档的区别见主方案。
