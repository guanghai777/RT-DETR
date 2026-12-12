# 方法二运行环境源码审查

> 审计快照：描述本次源码入库时的对象、环境和来源证据；后续 M2 实现与执行以[现行方案](../docs/plans/method2-epri-no-good.md)为准，不将下文的当时状态当作当前进度。

审查日期：2026-12-12（Asia/Shanghai）。范围：本机实际运行源码；未连接服务器，不能据此确认服务器副本与本机一致。

## 1. 交付范围与 Git 状态

初检时分支为 `main`，有 5 个方法一本机报告文件未提交，按要求暂停。用户随后授权提交，这些文件形成独立提交 `2b99b30693b5aa380e386d123f5bb42c93adf7a7`。

已获取 `origin/main` 的 `5feef84faec7a8de287cc1404d860e2fc830cb02`，并曾据此创建本地临时分支 `audit/method2-runtime-source`。用户后续明确要求“整个代码都上传 git”并“直接在 main 上提交”，本次最终交付改为 `main`，不推送临时分支。

原来 `.gitignore` 仅允许 `ultralytics/cfg/models/` 入库，实际框架源码不在 Git 中。本次将完整现有框架、辅助模块、CUDA/Triton 算子及安装构建源码按原目录纳入 Git，调整相应忽略规则。源码已直接受 Git 管理，`audit/runtime_source/` 仅保留位置说明，不重复复制。

新增框架及安装相关文件 965 个、14,115,031 字节，含 330 个 Python 文件、84 个 CUDA 文件、24 个 C++ 文件、422 个 `.h`、22 个 `.cuh`，以及构建文件和配套配置/文档。包括现有 CUTLASS 头文件及示例构建源码。数据集、权重、`runs/`、训练日志、Python/编译缓存、wheel 和系统元数据均不纳入。另有一份非 P0 的第三方 benchmark 含硬编码私人绝对路径，按敏感信息排除：`ultralytics/nn/extra_modules/mamba/benchmarks/benchmark_generation_mamba_simple.py`。原文件保留本地且未修改；不影响 P0 依赖或实际导入。

没有改写任何原模块内容、实验 YAML 或训练脚本/参数，没有新增 LRSA-DPB，没有启动训练。本次执行的前向和 SKA 梯度检查只使用随机小张量，不加载数据或权重，不使用优化器。

## 2. 环境与实际导入来源

本机既有训练命令记录指向 conda 环境 `rtdetr`；本次使用同一解释器。交互 shell 未激活该环境，`python` 不在其 PATH，系统 `python3` 为 3.10.12；以下版本来自训练环境，不混用系统 Python。

| 项目 | 实测 |
|---|---|
| Python | 3.10.22 |
| PyTorch | 2.1.0+cu121 |
| Torchvision | 0.16.0+cu121 |
| PyTorch 构建 CUDA | 12.1 |
| GPU | NVIDIA GeForce RTX 2060，1 张；PyTorch CUDA 可用 |
| 内核驱动 | 595.91.07（读取系统驱动版本文件） |
| NVML | `nvidia-smi` 返回 18：驱动/库版本不匹配，库版本 595.99；不能用它确认可用驱动栈 |
| CUDA Toolkit / nvcc | 当前 PATH 未找到 nvcc；不把 PyTorch 构建版本当作本机 Toolkit 版本 |
| Ultralytics | `__version__ = 8.0.201`，未安装为同名 distribution |
| timm / Triton | 1.0.31 / 2.1.0 |
| NumPy / einops / PyYAML | 1.26.4 / 0.8.2 / 6.0.4 |
| pytorch-wavelets / SciPy / thop | 1.3.0 / 1.15.3 / 0.1.1-2209072238 |
| mmcv / mmengine | 未查到 distribution；本次 P0 导入及功能检查不需要它们 |

实际 `ultralytics.__file__` 为 `<repo>/ultralytics/__init__.py`，`ultralytics.nn.tasks.__file__` 为 `<repo>/ultralytics/nn/tasks.py`。本报告和 JSON 用 `<repo>`、`<python-env>` 替换私人绝对路径，没有导出完整环境变量。

证据：[runtime_probe.json](runtime_probe.json)。`symbols` 包含实际对象的 `__module__`、源码位置、定义行和签名，`registry` 包含任务解析器最终绑定的对象；不是只按名称搜索。

## 3. 定义位置与依赖关系

表内行号对应本次未修改的原源码。完整包路径在链接中，运行时定义对象已用 inspect 核实。

| 模块/辅助项 | 实际定义位置 | 定义及调用关系 |
|---|---|---|
| C2f_LGLB | [extra_modules/block.py](../ultralytics/nn/extra_modules/block.py)，13343 | 继承基础 C2f，将 `self.m` 替换为 LGLBlock 列表 |
| LGLBlock | [MobileUViT.py](../ultralytics/nn/extra_modules/MobileUViT.py)，204 | LocalAgg → SelfAttn；默认 8 头、sr_ratio=2 |
| LocalAgg / CMlp | 同文件 159 / 93 | 深度卷积、BN、卷积式 MLP、乘性 sigmoid 调制 |
| SelfAttn / GlobalSparseAttn / Mlp | 同文件 180 / 112 / 74 | 位置深度卷积、LN、稀疏注意力及线性 MLP；DropPath 来自 timm |
| C2f_LSBlock | [extra_modules/block.py](../ultralytics/nn/extra_modules/block.py)，11744 | 继承 C2f，调用 `LSBlock(self.c, depth=1)` |
| LSBlock 的实际对象 | [backbone/lsnet.py](../ultralytics/nn/backbone/lsnet.py)，407 的 Block | `from ..backbone.lsnet import LSConv, Block as LSBlock`；不是 mamba_yolo.py:418 的同名类 |
| LSConv / LKP | 同文件 397 / 376 | LKP 生成位置相关 3×3 权重，SKA 聚合，BN 后加输入残差 |
| SKA / SkaFn | 同文件 203、207 / 126 | SKA 有重复定义，后一次绑定有效；SkaFn 是 autograd.Function |
| SKA Triton 内核 | 同文件 18、22、31、62、93 | `_grid`、`_idx`、`ska_fwd`、`ska_bwd_x`、`ska_bwd_w`；JITFunction 的 `.fn` 定位原函数 |
| LSBlock 辅助项 | 同文件 Conv2d_BN:211、Residual:261、FFN:274 | 此封装固定 depth=1、stage 默认 -1，实际走 LSConv，不走 stage=3 的 Attention 分支 |
| LRSA / TransformerEncoderLayer_LRSA | [extra_modules/transformer.py](../ultralytics/nn/extra_modules/transformer.py)，2519 / 2616 | 独立 Q 与联合 KV 投影，多尺度池化，包装成 BCHW 编码器 |
| DynamicPosBias / DPB_Attention / TransformerEncoderLayer_DPB | 同文件 860 / 896 / 987 | 坐标差 → MLP → 每头 bias → 全局同网格注意力 → BCHW 包装 |
| 编码器 LayerNorm | 同文件 94 | 默认 channels_first，按通道归一化；不是 block.py 或 LCGA.py 的其他同名实现 |
| AIFI / TransformerEncoderLayer | [modules/transformer.py](../ultralytics/nn/modules/transformer.py)，74 / 18 | 2D sin/cos 位置编码、全分辨率 MHA、线性 FFN；辅助函数在 modules/utils.py |
| SNI / GSConvE | [extra_modules/block.py](../ultralytics/nn/extra_modules/block.py)，12073 / 12088 | 固定系数 nearest 上采样 / 卷积分支拼接后 channel shuffle |
| Concat / Conv / RepConv | [modules/conv.py](../ultralytics/nn/modules/conv.py)，315 / 23 / 170 | torch.cat / Conv+BN+激活 / 重参数卷积；autopad 在同文件 14 |
| RepC3 / C2f | [modules/block.py](../ultralytics/nn/modules/block.py)，242 / 189 | RepC3 依赖 Conv、RepConv；两种定制 C2f 依赖基础 C2f |
| parse_model / yaml_model_load | [nn/tasks.py](../ultralytics/nn/tasks.py)，722 / 1119 | 模块解析和模型 YAML 加载；以函数名和 JSON 定位为准 |

LGL 的 GlobalSparseAttn 使用 `AvgPool2d(1, sr_ratio)`，即 kernel=1 的步进采样，不是 sr_ratio×sr_ratio 平均池化。Q/K/V 都来自采样后的 token；随后以逐通道 ConvTranspose2d 传播回原空间。默认路径需要适合 sr_ratio 的尺寸，不能据名称断言支持任意奇数高宽。

LSConv 的动态权重在 SKA 内按 `channel % weight_channels` 索引，LKP 默认 groups=8。SKA 的前向、输入梯度、权重梯度代码都在 lsnet.py 内，不依赖单独的 `.cu` 文件或 setup.py，使用 Triton JIT。其宽泛异常分支不是可用的 CPU 后备实现；未成功定义 SkaFn 时调用仍会失败。重复 SKA 类、backward 返回尾部额外 None 均原样保留，本次实测梯度正常。

完整工程还包含 DCNv3/DCNv4、selective_scan、mamba、rational_kat_cu、SFS_MSDeformAttn、TransNeXt 扩展及 CUTLASS 的现有源码和构建文件。这些不是本次 P0 的前向依赖，未逐一编译，不宣称所有可选算子在本环境可运行。

## 4. 导入、注册和 YAML 解析

`ultralytics/__init__.py` 导入 models，`nn/__init__.py` 导入 tasks。tasks 先导入 `nn.modules.*`、再导入 `nn.extra_modules.*`，并导入多个 backbone。两组包入口都是源码文件，本次均纳入 Git。

`nn/modules/__init__.py` 汇总 block、conv、head、transformer；`nn/extra_modules/__init__.py` 汇总 transformer、block 及其他定制模块。后两者的 `__all__` 将编码器封装、C2f_LGLB、C2f_LSBlock、SNI、GSConvE 导出到 tasks 的全局命名空间。LRSA、DynamicPosBias、DPB_Attention 和 LSBlock 本身未直接导出给 tasks，作为实现内部对象使用。没有发现针对这些 P0 类的独立装饰器注册表。

实际运行加载了 135 个 `ultralytics.nn` Python 模块，完整相对路径及 SHA256 见 runtime_probe.json 的 `loaded_nn_modules`。现在这些聚合导入依赖也在原目录受 Git 管理，不再只归档入口文件。

parse_model 的相关机制：

1. 从 `scales` 或 depth_multiple/width_multiple 取得缩放参数，遍历 backbone+head 的 `[from, repeats, module, args]`。
2. 模块字符串含 `nn.` 时从 torch.nn 取类，否则查 `globals()[m]`。失败的宽泛异常可能留下字符串，后续进入 timm 分支，不能把“名字未注册”一律理解为即时 KeyError。
3. 字符串参数尝试本地变量（如 nc）或 ast.literal_eval，未解析的字符串保留。激活配置使用 eval。
4. C2f_LGLB、C2f_LSBlock、GSConvE、RepC3 在显式通道分支中：输入通道来自 ch[from]；输出通道按 `make_divisible(min(c2,max_channels)*width,8)` 计算，类别数特例除外。
5. 两种 C2f 与 RepC3 还在内部重复分支中，将缩放后的 repeats 插入第 3 个位置，并将外层重复设为 1。GSConvE 不插入内部重复参数。
6. AIFI、LRSA/DPB 编码器封装只在 args 前补输入通道，输出通道不变。因此 `[1024]` 是 FFN 隐藏通道，不是输出通道或头数。
7. SNI 专用分支保留通道，仅传 up_f；Concat 的输出通道为所有输入通道之和；RTDETRDecoder 在参数位置 1 插入来源通道列表。
8. 保存层索引、from/type/参数量和通道列表；列表输出 backbone 还有索引偏移及补齐逻辑。

已用内存中的最小模型字典实际检查上述 P0 分支和 repeats=2 的内部重复；未写入/修改实验 YAML。已有四个单模块示例 YAML 及正式实验 YAML 继续使用原 Git 路径。

## 5. LRSA 的实际注意力流程

输入 `[B,C,H,W]`。LRSA 类默认 4 头，编码器封装默认传入 8 头；正式通道 C=256 时封装每头维度 d=32。内部断言 C 可被头数整除。

1. Query：默认 q_pooled_size=16；按长宽比做 adaptive_avg_pool2d。W≥H 时网格为 `(16, round(W*16/H+0.001))`，否则为 `(round(H*16/W+0.001),16)`。默认 q_conv=False，没有 Query 卷积。池化结果展平后由 `q: Linear(C,C,bias=False)` 投影，得到 `[B,heads,Nq,d]`。q_pooled_size≤1 时使用原网格。
2. K/V：依次按 pooled_sizes=`[11,8,6,4]` 进行同样的长宽比自适应池化。每尺度加独立 3×3 depthwise conv 的残差；按 H 行、W 列展平，沿 token 维按 11→8→6→4 的顺序拼接。对拼接结果做 LayerNorm(C)，再经 `kv: Linear(C,2C,bias=False)` 分出 K/V，均为 `[B,heads,Nkv,d]`。
3. logits=`Q @ K^T / sqrt(d)`，softmax 后乘 V，合并 heads，经 Linear(C,C)，恢复 Query 网格，双线性插值回 H×W，align_corners=False。
4. 编码器做残差、channels_first LayerNorm、1×1 Conv FFN/GELU/dropout、残差和第二个 LayerNorm。

| 输入特征网格 | Query 网格/token | K/V 网格（按实际拼接顺序） | K/V 总 token | logits（8头） |
|---|---|---|---:|---|
| 20×20 | 16×16 / 256 | 11×11=121；8×8=64；6×6=36；4×4=16 | 237 | B×8×256×237 |
| 20×30 | 16×24 / 384 | 11×17=187；8×12=96；6×9=54；4×6=24 | 361 | B×8×384×361 |

两组投影尺寸均已通过原模块 hook 实测。`num_elements` 只按方形预计算、未在 forward 使用，不应拿它代替非方形的实际 token 数。attn_drop/proj_drop 虽定义却未在 LRSA.forward 调用；注意力内部没有 DPB，没有暴露坐标或尺度 token 元数据。normalize_before、src_mask、src_key_padding_mask、pos 在该封装的计算路径未使用；也没有原 AIFI 的 2D sin/cos 编码。

## 6. DPB 的实际注意力流程

DPB_Attention 接收 `[B,N,C]`，独立使用时可指定 group_size 和头数；当前编码器写死 `DPB_Attention(c1,(20,20))`，没有把其 num_heads 参数传入，所以实际固定默认 8 头。

1. group_size=(Wh,Ww)，构造所有整数位移 `(Δh,Δw)`，范围分别为 `[1-Wh,Wh-1]`、`[1-Ww,Ww-1]`，展平为 `[(2Wh-1)(2Ww-1),2]` 的 float biases。这是几何相对位移，不是特征值或学习的位置 embedding 表。
2. 同网格坐标按行展平；Query 坐标减 Key 坐标。索引为 `(Δh+Wh-1)*(2Ww-1)+(Δw+Ww-1)`，形成 `[WhWw,WhWw]` 的 relative_position_index。
3. DynamicPosBias 收到 `dim=C//4`，内部又 `pos_dim=dim//4`。C=256 时隐藏维度为 16；输入 Linear(2,16)，经两组 LN/ReLU/Linear，再经 LN/ReLU/Linear(16,heads)，输出 `[(2Wh-1)(2Ww-1),heads]`。
4. 按 relative_position_index 取值并排列为 `[heads,N,N]`；广播到 batch，加到缩放后的 QK logits，随后 softmax、dropout、乘 V、输出投影及 dropout。Q/K/V 都来自同一个未池化 token 序列的联合 Linear(C,3C,bias=True)。
5. 当前封装把整张 BCHW 特征展平，未执行 CrossFormer 的分组或长短距离划分；其后使用与 LRSA 封装相似的 Conv FFN 和 channels_first LayerNorm。mask/pos/normalize_before 没有传入有效计算路径。

20×20 时：N=400；biases=[1521,2]；MLP 输出=[1521,8]；索引=[400,400]；最终 bias=[8,400,400]；C=256 时每头维度 32。两种 buffers 都 persistent=False，不进入 state_dict，构造时重建。

实测 `TransformerEncoderLayer_DPB(256,1024,num_heads=4)` 的内部仍是 8 头；20×20 输入成功，16×16 输入报 256 与 400 的维度不匹配。固定网格下即使 H×W=400 但 H/W 不同，几何关系也不能视作正确。

## 7. 接口兼容性与后续 LRSA-DPB 修改位置

两个编码器外部都是 BCHW→BCHW，构造签名相近，可以分别被当前解析器实例化。但内部注意力不直接兼容：LRSA 是池化后的跨网格矩形 logits（默认 256×237），DPB 当前是同一个固定网格的方形 bias（400×400），不能直接相加。

后续实现需要审慎修改的位置（本次均未修改）：

- extra_modules/transformer.py 的 LRSA.forward：在 softmax 前加入与实际 Q/K 网格、尺度顺序对应的 bias；保存每尺度尺寸和 token 偏移。必须先定义自适应池化 token 在原图坐标中的含义，不能用 237 个 token 的一维序号伪造二维相对位置。
- DynamicPosBias/DPB_Attention 的几何构造：当前整数位移母集和方形索引不能直接表示不同分辨率的 Q/K。需要明确跨尺度坐标、可能的非整数位移及尺度标识方案；现有源码没有这些定义，本报告不替它做设计。
- 编码器构造和参数传递：明确实际头数、隐藏维度及 dropout/mask/pos 的支持，不能沿用 DPB 封装忽略 num_heads 的行为。
- extra_modules/transformer.py 的 __all__、extra_modules/__init__.py、tasks.py 的导入及编码器专用通道分支：新类未来要显式导出并匹配 YAML 的 c1/cm/heads 位置；本次未新增注册或修改 YAML。
- 后续工程验证需覆盖方形/非方形、多个输入尺寸、heads、AMP、梯度和位置 buffer 的状态恢复；本次小张量检查不能代替这些验证。

## 8. 原始实现、移植差异与论文对应范围

对照版本是本次访问的上游源码，不等同于最初移植时的历史版本；URL、原文件 SHA256 和 AST 差异见 [upstream_comparison.json](upstream_comparison.json)。AST 一致仅指类代码，不证明整个包及训练行为一致。

| 模块 | 已核实的差异 |
|---|---|
| Concat、Conv、RepConv、C2f | 与 Ultralytics v8.0.201 对应类 AST 一致 |
| RepC3 | 与该 tag 不同：本机 cv1/cv2 输出为 `c_=int(c2*e)`，该 tag 输出为 c2。当前 e=0.5 的调用不能直接换成该 tag 实现 |
| SNI | 相对 rethinking-fpn 上游删除未使用的 c1/c2 构造参数，计算仍为 nearest 上采样乘 `1/up_f²`；系数不是学习参数 |
| GSConvE | 与 rethinking-fpn 对应类 AST 一致；两分支实际输出 `2*floor(c2/2)`，奇数 c2 不等于声明 c2；当前解析器通常向 8 对齐 |
| LRSA | 相对 LRFormer 的 PoolingAttention，改名并改为 BCHW 接口，将外传 d_convs 改为自有 ModuleList，默认 heads 2→4、q_pooled_size 1→16，返回 BCHW。封装使用 Conv FFN，不是直接复用原论文完整 Block |
| DynamicPosBias / DPB_Attention | 相对 CrossFormer，删除部分 flops/显示辅助方法、重命名 Attention、增加默认 8 头；项目 BCHW 封装另行固定 20×20，不能据“动态位置偏置”认定封装支持可变尺寸 |
| LGLB / LSBlock | C2f 替换是项目适配。LGLB 附近注释写 UniConvNet，但实际定义来自 MobileUViT.py；本次未找到足以确认其原论文版本和历史移植提交的材料，不按注释归属论文。LSBlock 实际为 lsnet.Block 的别名，不能与 Mamba-YOLO 同名类混为一谈 |

依据：[Ultralytics block v8.0.201](https://github.com/ultralytics/ultralytics/blob/v8.0.201/ultralytics/nn/modules/block.py)、[conv v8.0.201](https://github.com/ultralytics/ultralytics/blob/v8.0.201/ultralytics/nn/modules/conv.py)、[rethinking-fpn 实现](https://github.com/AlanLi1997/rethinking-fpn/blob/main/slimneck_v2/for_yolo/sn2-yolov5-v8/ultralytics/nn/modules.py)、[LRFormer 实现](https://github.com/yuhuan-wu/LRFormer/blob/master/mmseg/models/backbones/lrformer.py)、[CrossFormer 实现](https://github.com/cheerss/CrossFormer/blob/main/models/crossformer.py)。

LRFormer 的论文描述低分辨率注意力及局部深度卷积，不代表本项目的 Conv FFN 封装就是其完整 Block；CrossFormer 描述 DPB 可适应变化的尺寸，也不消除本项目固定 group_size 的限制。分别参见 [LRFormer 论文](https://arxiv.org/abs/2310.05026)、[CrossFormer 论文](https://arxiv.org/abs/2108.00154)。其他未取得原始版本证据的论文级差异明确保持未确认。

## 9. 完整性、已找到项与未确认项

已找到全部指定 P0：LGLB 主类和全部前向辅助类、LSBlock 的真实别名及 LKP/SKA/正反向 Triton 内核、LRSA 的 Q/KV 与池化实现、DPB 坐标索引及 MLP、AIFI、SNI、GSConvE、Concat、RepC3、解析器与导入入口。没有关键源码缺失项。

实际搜索和检查范围：项目 `ultralytics/nn/tasks.py`、`nn/modules/`、`nn/extra_modules/`、`nn/backbone/`、包入口、utils 依赖、安装构建文件；同时检查训练环境实际导入的模块对象和既有本机训练解释器记录。源码搜索使用包含忽略文件的 `rg -uuu`，避免漏掉原 `.gitignore` 排除的源码。没有用名称猜测路径。

尚不能确认：服务器副本一致性、LGLB 的精确原论文/历史版本、其他模块最初移植提交、所有非 P0 可选扩展的可编译性，以及当前系统完整 Toolkit 状态。这些不是已发现的 P0 源码缺失，不把它们描述为已通过。

验证证据：所有新增 Python 文件通过语法编译检查；17 个 P0 定义/辅助/入口文件与归档前记录逐字节相等；P0 及 135 个实际导入 nn 模块均在待提交文件中；新增框架文件有逐文件 SHA256。原模块前向和解析器分支成功；SKA CUDA 前向/输入梯度/权重梯度与 unfold 参考实现匹配（atol/rtol=1e-5）。DPB 的固定尺寸失败作为已确认问题保留，未修复。

`git diff --cached --check` 对原框架/安装文件报告 2,819 处既有空白格式提示，返回码 2；这些源码按要求原样保留。新增 audit 文件和 .gitignore 没有空白格式问题。该检查结果不等同于 Python 语法错误，亦未隐瞒为全部通过。

可复核命令（在仓库根目录）：

```bash
sha256sum -c audit/SHA256SUMS
python3 -B audit/verify_sources.py
conda run --no-capture-output -n rtdetr python -B audit/probe_runtime.py > /tmp/method2-runtime-check.json
git diff --cached --stat
git -c core.whitespace=cr-at-eol diff --cached --check
```

probe_runtime.py 依赖完整原工程及训练环境；不是一个新的模型实现。runtime_probe.json 为本次实际运行结果，不包含训练日志、数据、权重或私人绝对路径。
