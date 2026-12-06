# EPRI_v11_mirror4 数据质量审计报告

审计日期：2026年12月6日。审计对象为当前磁盘上的 train、valid、test 全部图片和 YOLO 标签。

数据格式与配对检查通过，但当前评测存在已确认的 train/test 同照片泄漏、train/valid 同场景风险，以及类别冲突、重复目标和漏标候选。全部 88 张测试图已由助手逐图视觉复核，其中 24 张被标记；另标记 1 张验证图的 2×2 px 异常框。标记数包含待明确的标注范围与低可辨性问题，不是已判定错误率。

打开 [离线可筛选审计图册](../../runs/dataset-audit/EPRI_v11_mirror4_2026-12-06/index.html)，可按类别、问题状态和文件名筛选，切换无框预览，进入原分辨率图片、整串局部和问题对照图。

## 各集合与类别数量

图片数是“包含该类别至少一个实例的图片数”，类别之间可以重叠，不能相加得到 split 总图片数。train 计入 900 张预生成镜像；未增强的源图文件为 train 300、valid 100、test 88，共 488 张，仍包含后述的同照片与同场景关系。

| 集合 | 图片总数 | 实例总数 | broken 图片 / 实例 | flash 图片 / 实例 | good 图片 / 实例 | string 图片 / 实例 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| train | 1,200 | 12,844 | 600 / 900 | 620 / 1,748 | 1152 / 8,892 | 1200 / 1,304 |
| valid | 100 | 1,517 | 53 / 70 | 51 / 204 | 98 / 1,118 | 100 / 125 |
| test | 88 | 1,184 | 52 / 69 | 36 / 95 | 88 / 911 | 88 / 109 |
| 合计 | 1,388 | 15,545 | 705 / 1,039 | 707 / 2,047 | 1,338 / 10,921 | 1,388 / 1,538 |

train 去掉镜像后的实例数为 3,211，其中 broken 225、flash 437、good 2,223、string 326；各类别含图数依次为 150、155、288、300。镜像使训练文件数与实例数扩大四倍，不增加独立场景。

明细：[class_counts.csv](../../runs/dataset-audit/EPRI_v11_mirror4_2026-12-06/class_counts.csv)、[objects.csv](../../runs/dataset-audit/EPRI_v11_mirror4_2026-12-06/objects.csv)、[inventory.json](../../runs/dataset-audit/EPRI_v11_mirror4_2026-12-06/inventory.json)。

## 与原始 IDID 官方测试统计的差异

本地 EPRI《Insulator Defect Image Dataset Version 1.2 ReadMe》Table 2-2（印刷页 2-1，PDF 第 7 页）列出下表官方数量；在线 EPRI Version 1.1 文档 Table 2-2（PDF 第 17 页）给出相同测试统计。文档描述的是 EPRI 持有的测试标注；公开副本未提供这些逐框测试标签。

| 项目 | 官方 ReadMe | 当前 v11 | 差额 | 当前 / 官方 |
| --- | ---: | ---: | ---: | ---: |
| 图片 | 88 | 88 | +0 | 1.000× |
| broken | 64 | 69 | +5 | 1.078× |
| flash | 89 | 95 | +6 | 1.067× |
| good | 147 | 911 | +764 | 6.197× |
| string | 103 | 109 | +6 | 1.058× |
| 总实例 | 403 | 1,184 | +781 | 2.938× |

总实例增加 781（193.80%），其中 good 增加 764，占总差额的 97.82%；broken、flash、string 分别增加 5、6、6。不是“88 张图被扩增成更多测试图片”。

图像内容核对：与本地 IDID 测试原图建立了 88 对互不重复的对应，160×160 灰度图在允许八种方向变换后，最低相关系数为 0.999919。80 张方向一致，img_09 至 img_16 共 8 张相对原图逆时针旋转 90°。这是高置信照片对应证据，并非逐字节相同。img_23 对应原始文件 170810.JPG；原始文件名在重命名后的 EPRI 目录中不存在，不代表照片内容不存在。

Roboflow 发布者明确说明测试标签由其后补。数量差异与其独立标注版本相符，尤其是更密集的 good 标注；但没有官方测试逐框标签，不能验证全部 781 个差额框的逐框来源，也不能据总量宣布新增标注全部正确或官方漏标。当前测试 mAP 应标明“Roboflow academic-it/epri-insulators v11 的重标注测试集”，不能与官方 403 实例标签下的指标直接混用。

版本还影响训练统计：官方 ReadMe 报告 1,596 张 / 7,568 实例；本地 IDID_V1.2 JSON 实际为 1,600 条记录 / 18,912 实例。它们不能当作同一份标签直接对比。

证据：[官方表格影像](../../runs/dataset-audit/EPRI_v11_mirror4_2026-12-06/sources/official_test_table.png)、[本地 ReadMe 文本](../../runs/dataset-audit/EPRI_v11_mirror4_2026-12-06/sources/IDID_V1.2_ReadMe.txt)、[官方在线文档](https://restservice.epri.com/publicdownload/000000003002017949/0/Product)、[Roboflow 版本说明](https://universe.roboflow.com/academic-it/epri-insulators)、[v11 划分](https://universe.roboflow.com/academic-it/epri-insulators/dataset/11)、[88 图对应表](../../runs/dataset-audit/EPRI_v11_mirror4_2026-12-06/idid_test_mapping.csv)。

## 测试集逐图视觉复核

覆盖全部 88 张测试图（22 张四图总览），并对选定问题检查无框原图局部与标注局部。另输出全部 109 个 string 框的扩边局部供复核；局部图已生成，不将“生成局部图”当作每个局部均完成独立专家判读。图中文字 #N 表示原始标签的第 N 行。红为 broken，黄为 flash，绿为 good，蓝为 string。

本轮视觉判读由助手完成，区分可计算事实、高置信视觉问题和需要专家判定的类别/范围问题；未自动修正任何标签。“未见明显问题”不能解释为保证没有隐蔽缺陷或漏标。

最优先的语义问题是 5 张测试图（img_02、05、06、07、30）中 17 对 flash/good 框覆盖同一片伞裙，IoU 为 0.728–0.958；这些不是正常的父子框重叠。img_12 还有 1 对 good 重复目标框。img_26、27、83 有明显的未框选单盘候选；不能仅凭存在 string 父框判定单盘标注完整。

| 图片 | 优先级 | 问题及定位 | 证据等级 |
| --- | --- | --- | --- |
| [test/img_02](../../runs/dataset-audit/EPRI_v11_mirror4_2026-12-06/test/details/T02_comparison.jpg) | P1 | 同两片伞裙分别被 flash #3/#4 和 good #5/#6 重复覆盖，IoU 0.846/0.874。需确认其正确状态；不应以格式合法认定语义一致。 | 框重叠事实确定，类别取舍待复核 |
| [test/img_05](../../runs/dataset-audit/EPRI_v11_mirror4_2026-12-06/test/details/T05_comparison.jpg) | P1 | 7 对 flash/good 框覆盖同片伞裙，IoU 0.771–0.958；不是 string 与子框的正常层级重叠。 | 框重叠事实确定，类别取舍待复核 |
| [test/img_06](../../runs/dataset-audit/EPRI_v11_mirror4_2026-12-06/test/annotated/img_06_jpg.rf.c5d803e57470f646fdeba8ab90d5b4b9.jpg) | P1 | flash #3/#4 与 good #6/#9 覆盖同片伞裙，IoU 0.781/0.728。 | 框重叠事实确定，类别取舍待复核 |
| [test/img_07](../../runs/dataset-audit/EPRI_v11_mirror4_2026-12-06/test/annotated/img_07_jpg.rf.a1936fc835f8ef95afd444590d02bd15.jpg) | P1 | 3 对 flash/good 框覆盖同片伞裙，IoU 0.853–0.914。 | 框重叠事实确定，类别取舍待复核 |
| [test/img_12](../../runs/dataset-audit/EPRI_v11_mirror4_2026-12-06/test/details/T12_comparison.jpg) | P1 | 最底部同一片 good 同时标为 #3 和 #15，IoU 0.813；两行数值并非完全相同，因此普通重复行检查无法检出。 | 高置信重复目标 |
| [test/img_23](../../runs/dataset-audit/EPRI_v11_mirror4_2026-12-06/test/annotated/img_23_jpg.rf.a81dd7c60851fea0bd35df9efefe2c72.jpg) | P0 | 与 train/img_296 为同一照片，仅 JPEG 重编码差异；训练集另含该照片的 h/v/d 镜像。对应本地 IDID 原图 170810.JPG。 | 已确认同一照片 |
| [test/img_26](../../runs/dataset-audit/EPRI_v11_mirror4_2026-12-06/test/details/T26_comparison.jpg) | P1 | 整串只有 string #1 与最底部 good #2；上方多片清晰可见的瓷伞裙没有任何 broken/flash/good 框。实际状态逐片待专家判定。 | 明显漏标候选 |
| [test/img_27](../../runs/dataset-audit/EPRI_v11_mirror4_2026-12-06/test/details/T27_comparison.jpg) | P1 | 顶部第一片及 broken #2 下方两片清晰伞裙没有子框；不能把已标整串框当作单盘标注完整。 | 明显漏标候选 |
| [test/img_30](../../runs/dataset-audit/EPRI_v11_mirror4_2026-12-06/test/annotated/img_30_jpg.rf.ac99053fa815e047ca498683c3438441.jpg) | P1 | 3 对 flash/good 框覆盖同片伞裙，IoU 0.738–0.854。 | 框重叠事实确定，类别取舍待复核 |
| [test/img_35](../../runs/dataset-audit/EPRI_v11_mirror4_2026-12-06/test/annotated/img_35_jpg.rf.b89525bbafc7c9014815e638ec96ace2.jpg) | P2 | broken #2 主要框住缺失后的局部残件，原图 137×82 px，640 输入短边 14.26 px；与许多 broken 的整片框口径不同。需统一框整片还是可见残件。 | 框选口径差异候选 |
| [test/img_39](../../runs/dataset-audit/EPRI_v11_mirror4_2026-12-06/test/details/T39_comparison.jpg) | P1 | good #5 为较窄上缘框，good #6 又覆盖同位置的完整伞裙，疑似同片重复；应检查两框对应对象及边界。与相邻 broken #2 的透视重叠需区分。 | 疑似重复及边界不一致 |
| [test/img_46](../../runs/dataset-audit/EPRI_v11_mirror4_2026-12-06/test/details/T46_comparison.jpg) | P2 | 左侧斜向盘形串有 string #2，但可见多片盘没有 good/缺陷子框；需核实是否属于瓷盘标注范围。聚合物长棒的细小伞裙不能按此规则机械补标。 | 疑似漏标或范围规则差异 |
| [test/img_47](../../runs/dataset-audit/EPRI_v11_mirror4_2026-12-06/test/annotated/img_47_jpg.rf.5d578d5eca86d83ea49861cf1c16b0d4.jpg) | P2 | 上方斜向盘形串 string #2 没有任何单盘子框；与 img_41 等斜串逐盘标注的范围不一致，材质及截断纳入规则待确认。 | 疑似漏标或范围规则差异 |
| [test/img_48](../../runs/dataset-audit/EPRI_v11_mirror4_2026-12-06/test/annotated/img_48_jpg.rf.9b38e4adf801b0d2f86542fd1a6d23d4.jpg) | P2 | 上方斜向盘形串 string #1 没有任何单盘子框；需确认材质和边缘截断对象纳入规则。 | 疑似漏标或范围规则差异 |
| [test/img_51](../../runs/dataset-audit/EPRI_v11_mirror4_2026-12-06/test/annotated/img_51_jpg.rf.4fe7285fe459d81b4456221bd29cd120.jpg) | P2 | 前景盘形串逐盘标注，背景另有可辨但失焦的盘形串未标；需明确背景和失焦目标是否忽略，不能直接断言所有背景均应补标。 | 范围规则待明确 |
| [test/img_54](../../runs/dataset-audit/EPRI_v11_mirror4_2026-12-06/test/details/T54_comparison.jpg) | P2 | 右下方另一串红色瓷盘部分入镜，但没有 string 或子框；与 img_53 边缘局部串仍标 string 的做法需要统一。 | 范围规则待明确 |
| [test/img_61](../../runs/dataset-audit/EPRI_v11_mirror4_2026-12-06/test/details/T61_comparison.jpg) | P2 | 图像上边缘可见部分伞裙没有单盘框；其他图片存在截断 good 框。需统一截断比例阈值，不能由此自动补标。 | 截断规则待明确 |
| [test/img_66](../../runs/dataset-audit/EPRI_v11_mirror4_2026-12-06/test/annotated/img_66_jpg.rf.7fa9f12cc625e4ef44f27a9be5b393cd.jpg) | P2 | 图像失焦，broken #2/#3/#4 缺口与盘片边界辨认困难；需使用原分辨率复核其框是否覆盖同一片完整目标。 | 低可辨性 |
| [test/img_69](../../runs/dataset-audit/EPRI_v11_mirror4_2026-12-06/test/annotated/img_69_jpg.rf.5c4549c115b29f1590836ca70a6577d6.jpg) | P2 | 右下边缘另一局部串有 string #2，但未逐盘标注；与主串的标注范围和其他截断图的处理需统一。 | 截断规则待明确 |
| [test/img_76](../../runs/dataset-audit/EPRI_v11_mirror4_2026-12-06/test/details/T76_comparison.jpg) | P2 | 左串末端 good #20 只有 72.2% 面积落入最佳 string 父框；父框边界与子框边界口径不一致。父子包含仅作复核提示，非 YOLO 格式错误。 | 几何事实确定，修改需求待复核 |
| [test/img_81](../../runs/dataset-audit/EPRI_v11_mirror4_2026-12-06/test/details/T81_comparison.jpg) | P2 | broken #2 对应盘片外缘仅有很小缺口，失焦与草叶遮挡降低可辨性；需核实是破损、遮挡还是正常轮廓，不自动改为 good。 | 待专家复核 |
| [test/img_83](../../runs/dataset-audit/EPRI_v11_mirror4_2026-12-06/test/details/T83_comparison.jpg) | P1 | good #16 下方最后一片清晰可见伞裙位于 string #1 内，却没有单盘框；原图与标注对照可直接定位。 | 明显漏标候选 |
| [test/img_86](../../runs/dataset-audit/EPRI_v11_mirror4_2026-12-06/test/details/T86_comparison.jpg) | P2 | 底部 good #13 只有 79.6% 面积落入 string #1，父框偏紧；图像失焦且白盘过曝，broken #2/#3 的细节也需专家复核。 | 几何事实确定，类别待复核 |
| [test/img_87](../../runs/dataset-audit/EPRI_v11_mirror4_2026-12-06/test/details/T87_comparison.jpg) | P2 | broken #2 主要表现为白色圆形斑块，未见与 img_88 同样明确的外缘缺失；需区分釉面闪络损伤、壳破损及反光，不自动改标签。 | 待专家复核 |
| [valid/img_328](../../runs/dataset-audit/EPRI_v11_mirror4_2026-12-06/test/details/valid_img328_tiny.jpg) | P1 | broken #3 原图仅 2×2 px，位于串顶连接处，不能对应可辨的独立盘片，640 拉伸后约 0.232×0.348 px。归一化数值合法，仍应优先检查是否误点残框。 | 尺寸与位置事实确定，疑似误点 |

可下载 [问题图片完整清单](../../runs/dataset-audit/EPRI_v11_mirror4_2026-12-06/problem_images.csv)（39 个文件，包含上表及跨集合关联的训练/验证文件；完整文件名、标签行号、原始归一化框、问题类型与证据链接）、[全部 88 张复核记录](../../runs/dataset-audit/EPRI_v11_mirror4_2026-12-06/test_visual_review.csv)、[自动结构候选](../../runs/dataset-audit/EPRI_v11_mirror4_2026-12-06/structural_review_candidates.csv)。

范围问题需要先明确规则：string 为整串父类，三个子类是盘形壳体的状态。部分图中的聚合物长棒只有 string 标注，不能把其每一片细小伞裙自动算成 good 漏标；对背景、失焦和截断瓷盘是否纳入，同样需要一致的规则。

![同一伞裙 flash 与 good 重复覆盖](../../runs/dataset-audit/EPRI_v11_mirror4_2026-12-06/test/details/T02_comparison.jpg)

![底部 good 重复目标](../../runs/dataset-audit/EPRI_v11_mirror4_2026-12-06/test/details/T12_comparison.jpg)

![清晰盘片缺少子框](../../runs/dataset-audit/EPRI_v11_mirror4_2026-12-06/test/details/T27_comparison.jpg)

## 完全重复与近似重复

完全重复检查对全部 1,388 张图片同时计算文件 SHA256 与带分辨率信息的 RGB 像素 SHA256：文件完全重复 0 对，解码像素完全重复 0 对，跨集合完全重复也为 0。JPEG 轻微重编码的同一照片会落在近似重复，而不是像素完全重复。

近似筛查先对 488 张源图考虑 4 个旋转及镜像共 8 种方向，取 pHash 汉明距离 ≤14 或 dHash ≤10，保留 164 对候选；其中 train 内 99、valid 内 1、test 内 2、train/valid 18、train/test 40、valid/test 4。62 对跨集合候选均已看对照图，只有下面的同照片对得到确认；其余 61 对没有确认同照片，不应直接删除。

补充使用 SIFT 局部特征检索（最多 500 点、最长边 640、Lowe 比率 0.72）及 RANSAC 单应性（3 px，至少 8 内点），得到 13 对几何候选。逐对查看后，确认同照片 1 对，另有跨 train/valid 的 3 对高置信同场景关系；其余 9 对位于集合内部，为同场景不同取景候选。重复检索是启发式筛查，对极端裁剪、无纹理和大视角变化不能保证穷尽。

| 范围 | 文件关系 | 判断与影响 |
| --- | --- | --- |
| train / test | train img_296 ↔ test img_23 | 同一照片已确认；train 的原图加 h/v/d 共 4 文件均关联 test 这一张图。test 受影响比例 1/88 = 1.14%。 |
| train / valid | train img_280 ↔ valid img_316 | 39 个 SIFT RANSAC 内点，视觉对应支持同场景、不同尺度/视角。 |
| train / valid | train img_283 ↔ valid img_279 | 24 个内点，连续盘片斑纹与底部接线对应，同场景不同取景。 |
| train / valid | train img_280 ↔ valid img_279 | 13 个内点，结合上述关系组成同场景组；不声称同一照片。 |

img_296 与 img_23 分辨率为 3680×2456，全分辨率 RGB 平均绝对差为 0.067500/255，相关系数 0.99995345。

同场景组涉及 train 的 2 张源图（含镜像为 8 文件）和 valid 的 2 张图（2%）；上面 3 条源图关系扩展为 12 条物理文件关系。训练镜像组内部的 1,800 对（300×C(4,2)）属于预期增强，不属于新增独立样本。跨集合风险源于源图划分/来源本身，镜像只是扩大关联文件数。未执行删除或重新划分。

证据：[同照片对照](../../runs/dataset-audit/EPRI_v11_mirror4_2026-12-06/duplicates/pair_058.jpg)、[同场景对照一](../../runs/dataset-audit/EPRI_v11_mirror4_2026-12-06/duplicates/sift_10.jpg)、[同场景对照二](../../runs/dataset-audit/EPRI_v11_mirror4_2026-12-06/duplicates/sift_11.jpg)、[全部物理文件关联](../../runs/dataset-audit/EPRI_v11_mirror4_2026-12-06/cross_split_leakage_all_files.csv)、[62 对候选复核](../../runs/dataset-audit/EPRI_v11_mirror4_2026-12-06/cross_split_hash_review.csv)、[SIFT 结果](../../runs/dataset-audit/EPRI_v11_mirror4_2026-12-06/local_feature_review.csv)、[集合内外全部哈希候选](../../runs/dataset-audit/EPRI_v11_mirror4_2026-12-06/near_duplicates.csv)。

## 类别定义与框合法性

| ID | 类名 | 标注对象与官方语义对应 |
| ---: | --- | --- |
| 0 | broken | 单片瓷壳破损，对应 conditions.shell = Broken。 |
| 1 | flash | 单片瓷壳闪络造成的釉面损伤，对应 conditions.glaze = Flashover damage；不能仅因阴影或污迹判为 flash。 |
| 2 | good | 无上述缺陷的单片瓷壳，对应 No issues；本地旧 JSON 的 notbroken-notflashed 也按该语义归入。 |
| 3 | string | 整串父对象，对应 string = 1；允许包含多片正常盘和缺陷盘。 |

数据目录与项目训练配置均为 nc=4、names=[broken, flash, good, string]，ID 顺序一致；train、val、test 路径解析到预期的 train/images、valid/images、test/images。所有 15,545 行均为五列 YOLO 矩形框，类别为 0–3 的整数，数值有限，宽高为正，中心与四角均在归一化范围内（四角容差 1e-6）。无缺失标签、孤立标签、空标签、精确重复标签行或损坏图片。全部 EXIF orientation=1。

与 EPRI_v11 源目录对比，488 张原图和对应标签逐字节一致，valid/test 均保持原样；900 份镜像标签逐行符合 x→1−x、y→1−y 规则（绝对容差 1e-8），分辨率一致。此次源图/镜像标签/分辨率一致性异常均为 0。镜像图像 JPEG 重编码质量不作为本轮标签合法性的判定依据。

本地 IDID 原始训练 JSON 的四类语义汇总为 broken 1,180、flash 2,564、good 13,364、string 1,804；除以四个原图/镜像变体后为 295、641、3,341、451，恰好等于当前 300 train 源图 +100 valid 的类别汇总。这支持语义映射一致，但不是逐框对齐证明；测试后补标签仍需独立审查。

合法性不等于标注质量：valid/img_328 第 3 行 broken 为 2×2 px，数值合法但疑似误点残框；train/valid/test 中分别有 68/11/18 对子框 IoU>0.6，另有 32/1/2 个子框不足 80% 面积落入任何 string 父框。这些全部列为结构候选；父子框本就应重叠，子框高重叠也必须结合透视、相邻盘和类别判读，不能机械清理。

证据：[配置与检查汇总](../../runs/dataset-audit/EPRI_v11_mirror4_2026-12-06/summary.json)、[格式异常清单](../../runs/dataset-audit/EPRI_v11_mirror4_2026-12-06/automatic_issues.csv)、[来源一致性异常](../../runs/dataset-audit/EPRI_v11_mirror4_2026-12-06/integrity_issues.csv)、[2×2 px 框可视化](../../runs/dataset-audit/EPRI_v11_mirror4_2026-12-06/test/details/valid_img328_tiny.jpg)、[旧 JSON 语义汇总](../../runs/dataset-audit/EPRI_v11_mirror4_2026-12-06/idid_training_semantic_counts.json)。

## 目标尺寸与缺陷可辨性

主口径为当前仓库 RT-DETR 的 640×640 stretch 输入，宽=640w、 高=640h。面积 <32² 为 small，32²–96² 为 medium，≥96² 为 large；这是缩放后统计，不是原图尺度的 COCO 指标。附表同时提供 640 letterbox、原图像素与相对面积，避免混用预处理口径。

下表先按 488 张源图统计，防止镜像重复加权；“短边 P10 / P50 / P90”单位为输入像素。

| 类别 | 实例 | 短边 P10 / P50 / P90 | small / medium / large | small 比例 | 短边 <16 px |
| --- | ---: | --- | --- | ---: | ---: |
| broken | 364 | 28.72 / 51.61 / 94.66 | 21 / 273 / 70 | 5.77% | 8 (2.20%) |
| flash | 736 | 32.32 / 54.35 / 101.13 | 1 / 599 / 136 | 0.14% | 0 (0.00%) |
| good | 4,252 | 30.40 / 48.52 / 85.99 | 92 / 3630 / 530 | 2.16% | 14 (0.33%) |
| string | 560 | 67.75 / 125.27 / 316.81 | 0 / 10 / 550 | 0.00% | 0 (0.00%) |

测试集单独统计：

| 类别 | 实例 | 短边 P10 / P50 / P90 | small 比例 | 短边 <16 px |
| --- | ---: | --- | ---: | ---: |
| broken | 69 | 21.06 / 35.75 / 49.88 | 21.74% | 6 (8.70%) |
| flash | 95 | 29.57 / 44.44 / 75.99 | 1.05% | 0 (0.00%) |
| good | 911 | 28.00 / 41.04 / 62.03 | 3.62% | 1 (0.11%) |
| string | 109 | 48.28 / 85.39 / 227.36 | 0.00% | 0 (0.00%) |

整体看，已标注缺陷框并非普遍过小；但 test 的 broken 有 15/69（21.74%）属于 small，6/69（8.70%）短边不足 16 px。train broken 的 small 仅 12/900（1.33%），短边中位数 60.20 px；test 中位数 35.75 px，测试缺陷比训练更小。valid 的极小 broken 主要还包括 2×2 px 可疑框，不应当作自然小目标困难度解释。

更关键的是“整个盘片框”与“实际缺口/烧蚀斑纹”不是同一种尺寸。broken 框中位短边 35.75 px，缺口自身可能只占几像素；在 P3 stride=8、P4 stride=16 上，对整个框也仅相当于约 4.47、2.23 个特征单元，细小缺口更少。flash 框较大也不保证釉面损伤细节充足。不能凭全类别小框比例低，就断言缺陷易于辨认。

明细：[全部集合四类尺寸分布](../../runs/dataset-audit/EPRI_v11_mirror4_2026-12-06/class_scales.csv)、[逐实例像素尺寸](../../runs/dataset-audit/EPRI_v11_mirror4_2026-12-06/objects.csv)、[极小目标清单](../../runs/dataset-audit/EPRI_v11_mirror4_2026-12-06/size_outliers.csv)。

![按 488 张源图统计的目标短边分布](../../runs/dataset-audit/EPRI_v11_mirror4_2026-12-06/figures/size_distribution.png)

## 处理优先级与审计边界

P0：在实验记录中披露 train/test 的同照片关联；train/valid 的同场景组也应披露。当前数据不作删图或重新划分。任何后续清理或独立评估视图均需另行决定。

P1：优先由领域标注人员复核 17 对 flash/good 冲突、good 重复目标、img_26/27/83 的漏标候选及 valid/img_328 的 2×2 px 框。确定缺陷类互斥或多标签规则，避免模型被要求对同一片盘同时输出 good 和缺陷。

P2：统一整片/残件框、遮挡、截断、背景、不同材质和父框范围；再复核失焦或过曝图片。报告中全部疑似项仅标记，不能用本轮视觉结果直接替换专家金标准，也不能从这些候选估计精确噪声率。近似检索无法证明所有潜在同场景均已找到。

原始图片、标签和 split 均未修改，未启动训练，也未下载或执行检测模型。结束时重新计算全部 1,388 张图片及 1,388 份标签的 SHA256，与扫描时相比变化为 0。

证据：[不可变性复核](../../runs/dataset-audit/EPRI_v11_mirror4_2026-12-06/immutability_verification.json)。所有可视化和机器可读明细放在独立 runs 目录，仓库仅新增审计脚本、轻量摘要、视觉发现记录与本报告。

## 复现与文件入口

```bash
/home/pan/miniconda3/envs/mujoco310/bin/python scripts/audit_epri_quality.py
/home/pan/miniconda3/envs/rtdetr/bin/python scripts/audit_epri_local_features.py
# 视觉发现记录是本轮判读，复跑统计不会自动生成新的视觉结论
/home/pan/miniconda3/envs/mujoco310/bin/python scripts/finalize_epri_quality_audit.py
```

输出目录：`runs/dataset-audit/EPRI_v11_mirror4_2026-12-06/`。核心入口为 `index.html`；`test/annotated/` 与 `test/raw/` 各 88 张，`test/strings/` 共 109 张，`test/contact/test_*.jpg` 共 22 张，`duplicates/` 保存跨集合与局部特征的并排对照。全部 CSV 使用 UTF-8 BOM，便于表格软件读取。
