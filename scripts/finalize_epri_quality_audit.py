#!/usr/bin/env python3
"""Join explicit visual findings to EPRI audit tables and build an offline report.

Does not infer visual verdicts from hashes; the review JSON is an explicit record
of the assistant's visual examination, not an expert adjudication.
"""
import csv
import html
import json
from collections import Counter
from pathlib import Path
from urllib.parse import quote
import subprocess

import numpy as np
from PIL import Image

from audit_epri_quality import ROOT, NAMES, write_csv, panel, sheet, render_details

OUT=ROOT/'runs/dataset-audit/EPRI_v11_mirror4_2026-12-06'
DOC=ROOT/'docs/dataset-audit'
REVIEW=DOC/'EPRI_v11_mirror4-visual-findings-2026-12-06.json'


def read_csv(name):
    return list(csv.DictReader((OUT/name).open(encoding='utf-8-sig')))


def main():
    review=json.loads(REVIEW.read_text())
    sources=OUT/'sources'
    sources.mkdir(exist_ok=True)
    source_pdf=ROOT/'datasets/IDID_V1.2/ReadMe -V1.2 for IDID (1).pdf'
    if not (sources/'official_test_table.png').exists():
        subprocess.run(['pdftoppm','-f','7','-singlefile','-scale-to','1600','-png',str(source_pdf),str(sources/'official_test_table')],check=True)
    if not (sources/'IDID_V1.2_ReadMe.txt').exists():
        subprocess.run(['pdftotext','-layout',str(source_pdf),str(sources/'IDID_V1.2_ReadMe.txt')],check=True)
    summary=json.loads((OUT/'summary.json').read_text())
    records=json.loads((OUT/'annotations.json').read_text())
    if not (OUT/'test/details/T02_comparison.jpg').exists():
        render_details(records,OUT)
    tests=[r for r in records if r['split']=='test']
    findings={r['id']:r for r in review['test_findings']}
    problems=[];review_rows=[]
    for i,r in enumerate(tests,1):
        f=findings.get(i)
        review_rows.append(dict(review_id=f'T{i:02d}',split='test',image=r['image'],
            reviewed=True,reviewer='assistant_visual_review',priority=f['priority'] if f else '',
            kind=f['kind'] if f else 'no_obvious_issue_observed',
            certainty=f['certainty'] if f else '非专家验收',
            note=f['note'] if f else review['default_test_verdict'],
            visualization=r['annotated'],raw=r['raw']))
        if f:
            row=dict(review_rows[-1]);row['lines']=';'.join(map(str,f['lines']))
            row['boxes']=json.dumps([b for b in r['boxes'] if b['line'] in f['lines']],ensure_ascii=False)
            row['detail']=f'test/details/T{i:02d}_comparison.jpg' if (OUT/f'test/details/T{i:02d}_comparison.jpg').exists() else r['annotated']
            problems.append(row)
    for f in review['additional_findings']:
        r=next(r for r in records if r['split']==f['split'] and r['image'].startswith(f['image_prefix']))
        problems.append(dict(review_id='V328',split=r['split'],image=r['image'],reviewed=True,reviewer='assistant_visual_review',
            priority=f['priority'],kind=f['kind'],certainty=f['certainty'],note=f['note'],
            visualization='test/details/valid_img328_tiny.jpg',raw='',lines=';'.join(map(str,f['lines'])),
            boxes=json.dumps([b for b in r['boxes'] if b['line'] in f['lines']],ensure_ascii=False),detail='test/details/valid_img328_tiny.jpg'))
    write_csv(OUT/'test_visual_review.csv',review_rows)
    annotation_problems=list(problems)
    cross=summary['cross_split_candidates']
    for i,p in enumerate(cross,1):
        p['pair_id']=f'H{i:03d}'
        p['status']='confirmed_same_photo' if i==58 else 'same_photo_not_confirmed_after_visual_review'
        p['review_note']='同一照片，重编码差异' if i==58 else '本轮对照未确认同一照片；全图哈希形似不等于重复，不据此删除。'
        p['visualization']=f'duplicates/pair_{i:03d}.jpg'
    write_csv(OUT/'cross_split_hash_review.csv',cross)
    # Explicitly reviewed local-feature correspondences add scene-level evidence.
    local=read_csv('local_feature_candidates.csv')
    scene=[]
    for i,p in enumerate(local,1):
        p['visualization']=f'duplicates/sift_{i:02d}.jpg'
        if not (OUT/p['visualization']).exists():
            items=[]
            for side in ['a','b']:
                r=next(r for r in records if r['split']==p['split_'+side] and r['image']==p['image_'+side])
                fp=OUT/'duplicates'/f'sift_{i:02d}_{side}.jpg'
                with Image.open(ROOT/r['image_path']) as source:
                    panel(source.convert('RGB'),r['boxes'],width=1400).save(fp,quality=93)
                items.append((r['split']+'/'+r['image'].split('_jpg')[0],fp))
            sheet(items,OUT/p['visualization'],cell=(1000,800))
        if p['image_a'].startswith('img_296_') and p['image_b'].startswith('img_23_'):
            p['status']='confirmed_same_photo'
        else:
            p['status']='same_scene_high_confidence_visual_candidate'
        if p['cross_split']=='True':scene.append(p)
    write_csv(OUT/'local_feature_review.csv',local)
    # Expand cross-split source relationships into all physical mirror files.
    expanded=[]
    for p in scene:
        family_a=[r for r in records if r['split']==p['split_a'] and (r['image']==p['image_a'] or r['image'].startswith(Path(p['image_a']).stem+'__mirror_'))]
        family_b=[r for r in records if r['split']==p['split_b'] and (r['image']==p['image_b'] or r['image'].startswith(Path(p['image_b']).stem+'__mirror_'))]
        for a in family_a:
            for b in family_b:
                expanded.append(dict(split_a=a['split'],image_a=a['image'],split_b=b['split'],image_b=b['image'],
                                     relationship=p['status'],source_visualization=p['visualization']))
    write_csv(OUT/'cross_split_leakage_all_files.csv',expanded)
    listed={(p['split'],p['image']) for p in problems}
    for p in expanded:
        for side in ['a','b']:
            key=(p['split_'+side],p['image_'+side])
            if key in listed:continue
            listed.add(key)
            exact=p['relationship']=='confirmed_same_photo'
            problems.append(dict(review_id='',split=key[0],image=key[1],reviewed=True,
                reviewer='source_pair_visual_review_and_mirror_manifest',priority='P0' if exact else 'P1',
                kind='cross_split_same_photo_family' if exact else 'cross_split_scene_family',
                certainty='同照片及其镜像' if exact else '高置信同场景风险，非同照片声明',
                note='该文件或其源图属于已列出的跨集合照片/场景关联；镜像关系由 manifest 确定。未删除、未重划。',
                visualization=p['source_visualization'],raw='',lines='',boxes='[]',detail=p['source_visualization']))
    write_csv(OUT/'problem_images.csv',problems)
    p=next(r for r in records if r['split']=='train' and r['image'].startswith('img_296_') and '__mirror_' not in r['image'])
    q=tests[22]
    a=np.asarray(Image.open(ROOT/p['image_path']).convert('RGB'),dtype=np.float32)
    b=np.asarray(Image.open(ROOT/q['image_path']).convert('RGB'),dtype=np.float32)
    same_photo=dict(train=p['image'],test=q['image'],shape=list(a.shape),rgb_mae=float(np.abs(a-b).mean()),
                    gray_or_rgb='RGB full resolution',rgb_corr=float(np.corrcoef(a.ravel(),b.ravel())[0,1]))
    del a,b
    (OUT/'confirmed_same_photo_metrics.json').write_text(json.dumps(same_photo,indent=2))
    official=json.loads((ROOT/'datasets/IDID_V1.2/Train_IDID_V1.2/Train/labels_v1.2.json').read_text())
    cc=Counter()
    for r in official:
        for obj in r['Labels']['objects']:
            cond=obj.get('conditions',{})
            if obj.get('string')==1:c='string'
            elif cond.get('shell')=='Broken':c='broken'
            elif cond.get('glaze')=='Flashover damage':c='flash'
            elif 'No issues' in cond or 'notbroken-notflashed' in cond:c='good'
            else:c='unmapped'
            cc[c]+=1
    (OUT/'idid_training_semantic_counts.json').write_text(json.dumps(dict(records=len(official),instances=sum(cc.values()),class_counts=cc,per_four_variants={k:v/4 for k,v in cc.items()}),indent=2))
    summary['visual_review']=dict(test_images_reviewed=88,test_images_flagged=len(findings),
        additional_validation_images_flagged=1,reviewer=review['reviewer'],test_flag_priorities=dict(Counter(f['priority'] for f in findings.values())))
    summary['leakage']=dict(same_photo_source_pairs=1,same_photo_physical_pairs=4,
        high_confidence_scene_source_pairs=3,high_confidence_scene_physical_pairs=12,
        validation_images_at_scene_risk=2,train_files_at_validation_scene_risk=8,
        same_photo_metrics=same_photo)
    summary['immutability']=json.loads((OUT/'immutability_verification.json').read_text())
    (OUT/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2))
    (DOC/'EPRI_v11_mirror4-quality-summary-2026-12-06.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2))
    # Offline HTML: embedded metadata, local assets, no fetch/server/dependencies.
    cards=[]
    for r,row in zip(tests,review_rows):
        cc=Counter(b['category'] for b in r['boxes'])
        cropfiles=sorted((OUT/'test/strings').glob(Path(r['image']).stem+'__line_*.jpg'))
        crops=' '.join(f'<a href="{quote(str(p.relative_to(OUT)))}">串局部 {i+1}</a>' for i,p in enumerate(cropfiles))
        note=html.escape(row['note'])
        detail=OUT/f'test/details/{row["review_id"]}_comparison.jpg'
        more=f' · <a href="{detail.relative_to(OUT)}">问题局部对照</a>' if detail.exists() else ''
        cards.append(f'''<article data-kind="{row['kind']}" data-flag="{bool(row['priority'])}" data-classes="{' '.join(cc)}" id="{row['review_id']}">
<h2>{row['review_id']} {r['image'].split('_jpg')[0]} <span>{row['priority'] or '已查看'}</span></h2>
<p class="filename">{r['image']}</p><p>{' / '.join(f'{c}: {cc[c]}' for c in NAMES)}</p>
<a class="photo-link" href="{r['annotated']}"><img loading="lazy" data-ann="{r['annotated']}" data-raw="{r['raw']}" src="{r['annotated']}" alt="{r['image']} 标注预览"></a>
<p class="note">{note}</p><p>{html.escape(row['certainty'])}</p><p><a href="{r['annotated']}">大图标注</a> · <a href="{r['raw']}">无框预览</a> · <a href="../../../{quote(r['image_path'])}">原分辨率图片</a>{more}</p><p>{crops}</p></article>''')
    dupcards=''.join(f'<article><h2>{p["split_a"]}/{p["image_a"].split("_jpg")[0]} ↔ {p["split_b"]}/{p["image_b"].split("_jpg")[0]}</h2><p>{p["status"]}</p><a href="{p["visualization"]}"><img loading="lazy" src="{p["visualization"]}" alt="跨集合对照"></a></article>' for p in scene)
    page='''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>EPRI_v11_mirror4 数据质量审计</title>
<style>body{margin:0;background:#10151e;color:#e4eaf3;font:16px/1.6 system-ui,sans-serif}header,main{max-width:1550px;margin:auto;padding:24px}a{color:#78c7ff}h1{font-size:30px}h2{font-size:19px}.bar{position:sticky;top:0;background:#182230;padding:15px;z-index:2;display:flex;gap:16px;flex-wrap:wrap}.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(430px,1fr));gap:22px}article{background:#1a2331;padding:18px;border-radius:10px}article img{width:100%;max-height:670px;object-fit:contain;background:#10151e}span{color:#ffbb66}.filename{font:12px monospace;overflow-wrap:anywhere;color:#a9bbd4}.note{border-left:3px solid #ffbb66;padding-left:12px}select,input,button{font:inherit;padding:5px}table{border-collapse:collapse}td,th{border:1px solid #526174;padding:8px}#count{color:#a2ddff}[hidden]{display:none!important}@media(max-width:520px){.grid{grid-template-columns:1fr}header,main{padding:12px}}</style>
<header><h1>EPRI_v11_mirror4 数据质量审计</h1><p>2026年12月6日 · 1,388 张 / 15,545 个标注 · 88 张测试图逐图视觉复核</p>
<p>格式与配对检查通过；存在同照片泄漏、同场景风险、类别冲突及漏标候选。视觉判断由助手完成，疑似错误均仅作标记。</p>
<p><a href="../../../docs/dataset-audit/EPRI_v11_mirror4-quality-audit-2026-12-06.md">完整报告</a> · <a href="problem_images.csv">问题图片 CSV</a> · <a href="test_visual_review.csv">88 张复核记录</a> · <a href="class_scales.csv">尺寸统计</a> · <a href="cross_split_leakage_all_files.csv">跨集合关联文件</a></p>
<p>颜色：<span style="color:#ff394f">broken 红</span> / <span style="color:#ffb000">flash 黄</span> / <span style="color:#22e788">good 绿</span> / <span style="color:#45bcff">string 蓝</span>。#数字为原标签行号。</p></header>
<main><div class="bar"><label>类别 <select id="cls"><option value="">全部</option><option>broken</option><option>flash</option><option>good</option><option>string</option></select></label><label><input type="checkbox" id="flag">只看标记图片</label><label><input type="checkbox" id="raw">显示无框预览</label><label>检索 <input id="q" size="15" placeholder="T26 / 漏标 / img_26"></label><span id="count"></span></div><div id="tests" class="grid">'''+''.join(cards)+'''</div><h1>跨集合同照片与同场景风险</h1><p>以下 1 对同照片已确认，另 3 对为局部特征与视觉支持的高置信同场景关系。镜像扩展后的完整文件关系在 CSV 中。</p><div class="grid">'''+dupcards+'''</div><h1>目标尺寸</h1><img style="width:100%" src="figures/size_distribution.png" alt="目标短边直方图与累积分布"><h1>官方测试集统计</h1><p>官方文档 88 图 / 403 实例；当前版本 88 图 / 1,184 实例。good 增加 764，占总差额 97.82%。不能直接把当前评测称为官方标签基准。</p><a href="sources/official_test_table.png"><img style="max-width:800px;width:100%" src="sources/official_test_table.png" alt="官方 Table 2-2"></a></main>
<script>function update(){const c=document.getElementById('cls').value,f=document.getElementById('flag').checked,r=document.getElementById('raw').checked,q=document.getElementById('q').value.toLowerCase();let n=0;document.querySelectorAll('#tests article').forEach(a=>{a.hidden=!!((c&&!a.dataset.classes.split(' ').includes(c))||(f&&a.dataset.flag!=='True')||(q&&!a.textContent.toLowerCase().includes(q)));if(!a.hidden)n++;const im=a.querySelector('img');im.src=r?im.dataset.raw:im.dataset.ann;a.querySelector('.photo-link').href=im.src});document.getElementById('count').textContent=`显示 ${n} / 88 张`}document.querySelectorAll('.bar input,.bar select').forEach(e=>e.addEventListener('input',update));update();</script></html>'''
    (OUT/'index.html').write_text(page,encoding='utf-8')
    # Markdown report uses the repository's established documentation destination.
    rel='../../runs/dataset-audit/EPRI_v11_mirror4_2026-12-06'
    md=['# EPRI_v11_mirror4 数据质量审计报告','',
        '审计日期：2026年12月6日。审计对象为当前磁盘上的 train、valid、test 全部图片和 YOLO 标签。', '',
        f'数据格式与配对检查通过，但当前评测存在已确认的 train/test 同照片泄漏、train/valid 同场景风险，以及类别冲突、重复目标和漏标候选。全部 88 张测试图已由助手逐图视觉复核，其中 {len(findings)} 张被标记；另标记 1 张验证图的 2×2 px 异常框。标记数包含待明确的标注范围与低可辨性问题，不是已判定错误率。', '',
        f'打开 [离线可筛选审计图册]({rel}/index.html)，可按类别、问题状态和文件名筛选，切换无框预览，进入原分辨率图片、整串局部和问题对照图。', '',
        '## 各集合与类别数量','',
        '图片数是“包含该类别至少一个实例的图片数”，类别之间可以重叠，不能相加得到 split 总图片数。train 计入 900 张预生成镜像；未增强的源图文件为 train 300、valid 100、test 88，共 488 张，仍包含后述的同照片与同场景关系。', '',
        '| 集合 | 图片总数 | 实例总数 | broken 图片 / 实例 | flash 图片 / 实例 | good 图片 / 实例 | string 图片 / 实例 |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: |']
    for s,st in summary['splits'].items():
        cells=[f'{st["images_per_class"].get(c,0)} / {st["instances_per_class"].get(c,0):,}' for c in NAMES]
        md.append(f'| {s} | {st["images"]:,} | {st["instances"]:,} | '+' | '.join(cells)+' |')
    md+=['| 合计 | 1,388 | 15,545 | 705 / 1,039 | 707 / 2,047 | 1,338 / 10,921 | 1,388 / 1,538 |','',
        'train 去掉镜像后的实例数为 3,211，其中 broken 225、flash 437、good 2,223、string 326；各类别含图数依次为 150、155、288、300。镜像使训练文件数与实例数扩大四倍，不增加独立场景。', '',
        f'明细：[class_counts.csv]({rel}/class_counts.csv)、[objects.csv]({rel}/objects.csv)、[inventory.json]({rel}/inventory.json)。', '',
        '## 与原始 IDID 官方测试统计的差异','',
        '本地 EPRI《Insulator Defect Image Dataset Version 1.2 ReadMe》Table 2-2（印刷页 2-1，PDF 第 7 页）列出下表官方数量；在线 EPRI Version 1.1 文档 Table 2-2（PDF 第 17 页）给出相同测试统计。文档描述的是 EPRI 持有的测试标注；公开副本未提供这些逐框测试标签。', '',
        '| 项目 | 官方 ReadMe | 当前 v11 | 差额 | 当前 / 官方 |','| --- | ---: | ---: | ---: | ---: |']
    for c,a,b in [('图片',88,88),('broken',64,69),('flash',89,95),('good',147,911),('string',103,109),('总实例',403,1184)]:
        md.append(f'| {c} | {a:,} | {b:,} | {b-a:+,} | {b/a:.3f}× |')
    md+=['',
        '总实例增加 781（193.80%），其中 good 增加 764，占总差额的 97.82%；broken、flash、string 分别增加 5、6、6。不是“88 张图被扩增成更多测试图片”。', '',
        f'图像内容核对：与本地 IDID 测试原图建立了 88 对互不重复的对应，160×160 灰度图在允许八种方向变换后，最低相关系数为 {min(float(r["corr"]) for r in read_csv("idid_test_mapping.csv")):.6f}。80 张方向一致，img_09 至 img_16 共 8 张相对原图逆时针旋转 90°。这是高置信照片对应证据，并非逐字节相同。img_23 对应原始文件 170810.JPG；原始文件名在重命名后的 EPRI 目录中不存在，不代表照片内容不存在。', '',
        'Roboflow 发布者明确说明测试标签由其后补。数量差异与其独立标注版本相符，尤其是更密集的 good 标注；但没有官方测试逐框标签，不能验证全部 781 个差额框的逐框来源，也不能据总量宣布新增标注全部正确或官方漏标。当前测试 mAP 应标明“Roboflow academic-it/epri-insulators v11 的重标注测试集”，不能与官方 403 实例标签下的指标直接混用。', '',
        '版本还影响训练统计：官方 ReadMe 报告 1,596 张 / 7,568 实例；本地 IDID_V1.2 JSON 实际为 1,600 条记录 / 18,912 实例。它们不能当作同一份标签直接对比。', '',
        f'证据：[官方表格影像]({rel}/sources/official_test_table.png)、[本地 ReadMe 文本]({rel}/sources/IDID_V1.2_ReadMe.txt)、[官方在线文档](https://restservice.epri.com/publicdownload/000000003002017949/0/Product)、[Roboflow 版本说明](https://universe.roboflow.com/academic-it/epri-insulators)、[v11 划分](https://universe.roboflow.com/academic-it/epri-insulators/dataset/11)、[88 图对应表]({rel}/idid_test_mapping.csv)。', '',
        '## 测试集逐图视觉复核','',
        '覆盖全部 88 张测试图（22 张四图总览），并对选定问题检查无框原图局部与标注局部。另输出全部 109 个 string 框的扩边局部供复核；局部图已生成，不将“生成局部图”当作每个局部均完成独立专家判读。图中文字 #N 表示原始标签的第 N 行。红为 broken，黄为 flash，绿为 good，蓝为 string。', '',
        '本轮视觉判读由助手完成，区分可计算事实、高置信视觉问题和需要专家判定的类别/范围问题；未自动修正任何标签。“未见明显问题”不能解释为保证没有隐蔽缺陷或漏标。', '',
        '最优先的语义问题是 5 张测试图（img_02、05、06、07、30）中 17 对 flash/good 框覆盖同一片伞裙，IoU 为 0.728–0.958；这些不是正常的父子框重叠。img_12 还有 1 对 good 重复目标框。img_26、27、83 有明显的未框选单盘候选；不能仅凭存在 string 父框判定单盘标注完整。', '',
        '| 图片 | 优先级 | 问题及定位 | 证据等级 |','| --- | --- | --- | --- |']
    for row in annotation_problems:
        label=f'{row["split"]}/{row["image"].split("_jpg")[0]}'
        md.append(f'| [{label}]({rel}/{row["detail"]}) | {row["priority"]} | {row["note"]} | {row["certainty"]} |')
    md+=['',f'可下载 [问题图片完整清单]({rel}/problem_images.csv)（{len(problems)} 个文件，包含上表及跨集合关联的训练/验证文件；完整文件名、标签行号、原始归一化框、问题类型与证据链接）、[全部 88 张复核记录]({rel}/test_visual_review.csv)、[自动结构候选]({rel}/structural_review_candidates.csv)。', '',
        '范围问题需要先明确规则：string 为整串父类，三个子类是盘形壳体的状态。部分图中的聚合物长棒只有 string 标注，不能把其每一片细小伞裙自动算成 good 漏标；对背景、失焦和截断瓷盘是否纳入，同样需要一致的规则。', '',
        f'![同一伞裙 flash 与 good 重复覆盖]({rel}/test/details/T02_comparison.jpg)', '',
        f'![底部 good 重复目标]({rel}/test/details/T12_comparison.jpg)', '',
        f'![清晰盘片缺少子框]({rel}/test/details/T27_comparison.jpg)', '',
        '## 完全重复与近似重复','',
        '完全重复检查对全部 1,388 张图片同时计算文件 SHA256 与带分辨率信息的 RGB 像素 SHA256：文件完全重复 0 对，解码像素完全重复 0 对，跨集合完全重复也为 0。JPEG 轻微重编码的同一照片会落在近似重复，而不是像素完全重复。', '',
        '近似筛查先对 488 张源图考虑 4 个旋转及镜像共 8 种方向，取 pHash 汉明距离 ≤14 或 dHash ≤10，保留 164 对候选；其中 train 内 99、valid 内 1、test 内 2、train/valid 18、train/test 40、valid/test 4。62 对跨集合候选均已看对照图，只有下面的同照片对得到确认；其余 61 对没有确认同照片，不应直接删除。', '',
        '补充使用 SIFT 局部特征检索（最多 500 点、最长边 640、Lowe 比率 0.72）及 RANSAC 单应性（3 px，至少 8 内点），得到 13 对几何候选。逐对查看后，确认同照片 1 对，另有跨 train/valid 的 3 对高置信同场景关系；其余 9 对位于集合内部，为同场景不同取景候选。重复检索是启发式筛查，对极端裁剪、无纹理和大视角变化不能保证穷尽。', '',
        '| 范围 | 文件关系 | 判断与影响 |','| --- | --- | --- |',
        '| train / test | train img_296 ↔ test img_23 | 同一照片已确认；train 的原图加 h/v/d 共 4 文件均关联 test 这一张图。test 受影响比例 1/88 = 1.14%。 |',
        '| train / valid | train img_280 ↔ valid img_316 | 39 个 SIFT RANSAC 内点，视觉对应支持同场景、不同尺度/视角。 |',
        '| train / valid | train img_283 ↔ valid img_279 | 24 个内点，连续盘片斑纹与底部接线对应，同场景不同取景。 |',
        '| train / valid | train img_280 ↔ valid img_279 | 13 个内点，结合上述关系组成同场景组；不声称同一照片。 |','',
        f'img_296 与 img_23 分辨率为 {same_photo["shape"][1]}×{same_photo["shape"][0]}，全分辨率 RGB 平均绝对差为 {same_photo["rgb_mae"]:.6f}/255，相关系数 {same_photo["rgb_corr"]:.8f}。', '',
        '同场景组涉及 train 的 2 张源图（含镜像为 8 文件）和 valid 的 2 张图（2%）；上面 3 条源图关系扩展为 12 条物理文件关系。训练镜像组内部的 1,800 对（300×C(4,2)）属于预期增强，不属于新增独立样本。跨集合风险源于源图划分/来源本身，镜像只是扩大关联文件数。未执行删除或重新划分。', '',
        f'证据：[同照片对照]({rel}/duplicates/pair_058.jpg)、[同场景对照一]({rel}/duplicates/sift_10.jpg)、[同场景对照二]({rel}/duplicates/sift_11.jpg)、[全部物理文件关联]({rel}/cross_split_leakage_all_files.csv)、[62 对候选复核]({rel}/cross_split_hash_review.csv)、[SIFT 结果]({rel}/local_feature_review.csv)、[集合内外全部哈希候选]({rel}/near_duplicates.csv)。', '',
        '## 类别定义与框合法性','',
        '| ID | 类名 | 标注对象与官方语义对应 |','| ---: | --- | --- |',
        '| 0 | broken | 单片瓷壳破损，对应 conditions.shell = Broken。 |',
        '| 1 | flash | 单片瓷壳闪络造成的釉面损伤，对应 conditions.glaze = Flashover damage；不能仅因阴影或污迹判为 flash。 |',
        '| 2 | good | 无上述缺陷的单片瓷壳，对应 No issues；本地旧 JSON 的 notbroken-notflashed 也按该语义归入。 |',
        '| 3 | string | 整串父对象，对应 string = 1；允许包含多片正常盘和缺陷盘。 |','',
        '数据目录与项目训练配置均为 nc=4、names=[broken, flash, good, string]，ID 顺序一致；train、val、test 路径解析到预期的 train/images、valid/images、test/images。所有 15,545 行均为五列 YOLO 矩形框，类别为 0–3 的整数，数值有限，宽高为正，中心与四角均在归一化范围内（四角容差 1e-6）。无缺失标签、孤立标签、空标签、精确重复标签行或损坏图片。全部 EXIF orientation=1。', '',
        '与 EPRI_v11 源目录对比，488 张原图和对应标签逐字节一致，valid/test 均保持原样；900 份镜像标签逐行符合 x→1−x、y→1−y 规则（绝对容差 1e-8），分辨率一致。此次源图/镜像标签/分辨率一致性异常均为 0。镜像图像 JPEG 重编码质量不作为本轮标签合法性的判定依据。', '',
        '本地 IDID 原始训练 JSON 的四类语义汇总为 broken 1,180、flash 2,564、good 13,364、string 1,804；除以四个原图/镜像变体后为 295、641、3,341、451，恰好等于当前 300 train 源图 +100 valid 的类别汇总。这支持语义映射一致，但不是逐框对齐证明；测试后补标签仍需独立审查。', '',
        '合法性不等于标注质量：valid/img_328 第 3 行 broken 为 2×2 px，数值合法但疑似误点残框；train/valid/test 中分别有 68/11/18 对子框 IoU>0.6，另有 32/1/2 个子框不足 80% 面积落入任何 string 父框。这些全部列为结构候选；父子框本就应重叠，子框高重叠也必须结合透视、相邻盘和类别判读，不能机械清理。', '',
        f'证据：[配置与检查汇总]({rel}/summary.json)、[格式异常清单]({rel}/automatic_issues.csv)、[来源一致性异常]({rel}/integrity_issues.csv)、[2×2 px 框可视化]({rel}/test/details/valid_img328_tiny.jpg)、[旧 JSON 语义汇总]({rel}/idid_training_semantic_counts.json)。', '',
        '## 目标尺寸与缺陷可辨性','',
        '主口径为当前仓库 RT-DETR 的 640×640 stretch 输入，宽=640w、 高=640h。面积 <32² 为 small，32²–96² 为 medium，≥96² 为 large；这是缩放后统计，不是原图尺度的 COCO 指标。附表同时提供 640 letterbox、原图像素与相对面积，避免混用预处理口径。', '',
        '下表先按 488 张源图统计，防止镜像重复加权；“短边 P10 / P50 / P90”单位为输入像素。', '',
        '| 类别 | 实例 | 短边 P10 / P50 / P90 | small / medium / large | small 比例 | 短边 <16 px |','| --- | ---: | --- | --- | ---: | ---: |']
    scales=read_csv('class_scales.csv')
    for r in scales:
        if r['split']=='originals_only' and r['mode']=='stretch640':
            n=int(r['n']);md.append(f'| {r["category"]} | {n:,} | {float(r["short_p10"]):.2f} / {float(r["short_p50"]):.2f} / {float(r["short_p90"]):.2f} | {r["small_n"]} / {r["medium_n"]} / {r["large_n"]} | {int(r["small_n"])/n:.2%} | {r["short_lt16_n"]} ({int(r["short_lt16_n"])/n:.2%}) |')
    md+=['','测试集单独统计：','','| 类别 | 实例 | 短边 P10 / P50 / P90 | small 比例 | 短边 <16 px |','| --- | ---: | --- | ---: | ---: |']
    for r in scales:
        if r['split']=='test' and r['mode']=='stretch640':
            n=int(r['n']);md.append(f'| {r["category"]} | {n} | {float(r["short_p10"]):.2f} / {float(r["short_p50"]):.2f} / {float(r["short_p90"]):.2f} | {int(r["small_n"])/n:.2%} | {r["short_lt16_n"]} ({int(r["short_lt16_n"])/n:.2%}) |')
    md+=['',
        '整体看，已标注缺陷框并非普遍过小；但 test 的 broken 有 15/69（21.74%）属于 small，6/69（8.70%）短边不足 16 px。train broken 的 small 仅 12/900（1.33%），短边中位数 60.20 px；test 中位数 35.75 px，测试缺陷比训练更小。valid 的极小 broken 主要还包括 2×2 px 可疑框，不应当作自然小目标困难度解释。', '',
        '更关键的是“整个盘片框”与“实际缺口/烧蚀斑纹”不是同一种尺寸。broken 框中位短边 35.75 px，缺口自身可能只占几像素；在 P3 stride=8、P4 stride=16 上，对整个框也仅相当于约 4.47、2.23 个特征单元，细小缺口更少。flash 框较大也不保证釉面损伤细节充足。不能凭全类别小框比例低，就断言缺陷易于辨认。', '',
        f'明细：[全部集合四类尺寸分布]({rel}/class_scales.csv)、[逐实例像素尺寸]({rel}/objects.csv)、[极小目标清单]({rel}/size_outliers.csv)。', '',
        f'![按 488 张源图统计的目标短边分布]({rel}/figures/size_distribution.png)', '',
        '## 处理优先级与审计边界','',
        'P0：在实验记录中披露 train/test 的同照片关联；train/valid 的同场景组也应披露。当前数据不作删图或重新划分。任何后续清理或独立评估视图均需另行决定。', '',
        'P1：优先由领域标注人员复核 17 对 flash/good 冲突、good 重复目标、img_26/27/83 的漏标候选及 valid/img_328 的 2×2 px 框。确定缺陷类互斥或多标签规则，避免模型被要求对同一片盘同时输出 good 和缺陷。', '',
        'P2：统一整片/残件框、遮挡、截断、背景、不同材质和父框范围；再复核失焦或过曝图片。报告中全部疑似项仅标记，不能用本轮视觉结果直接替换专家金标准，也不能从这些候选估计精确噪声率。近似检索无法证明所有潜在同场景均已找到。', '',
        '原始图片、标签和 split 均未修改，未启动训练，也未下载或执行检测模型。结束时重新计算全部 1,388 张图片及 1,388 份标签的 SHA256，与扫描时相比变化为 0。', '',
        f'证据：[不可变性复核]({rel}/immutability_verification.json)。所有可视化和机器可读明细放在独立 runs 目录，仓库仅新增审计脚本、轻量摘要、视觉发现记录与本报告。', '',
        '## 复现与文件入口','',
        '```bash',
        '/home/pan/miniconda3/envs/mujoco310/bin/python scripts/audit_epri_quality.py',
        '/home/pan/miniconda3/envs/rtdetr/bin/python scripts/audit_epri_local_features.py',
        '# 视觉发现记录是本轮判读，复跑统计不会自动生成新的视觉结论',
        '/home/pan/miniconda3/envs/mujoco310/bin/python scripts/finalize_epri_quality_audit.py',
        '```','',
        '输出目录：`runs/dataset-audit/EPRI_v11_mirror4_2026-12-06/`。核心入口为 `index.html`；`test/annotated/` 与 `test/raw/` 各 88 张，`test/strings/` 共 109 张，`test/contact/test_*.jpg` 共 22 张，`duplicates/` 保存跨集合与局部特征的并排对照。全部 CSV 使用 UTF-8 BOM，便于表格软件读取。','']
    (DOC/'EPRI_v11_mirror4-quality-audit-2026-12-06.md').write_text('\n'.join(md),encoding='utf-8')
    (OUT/'report.md').write_text('\n'.join(md).replace(rel,'.'),encoding='utf-8')
    print(json.dumps(dict(test_reviewed=len(review_rows),test_flagged=len(findings),problem_images=len(problems),leakage_physical_pairs=len(expanded),same_photo=same_photo),ensure_ascii=False,indent=2))


if __name__=='__main__':main()
