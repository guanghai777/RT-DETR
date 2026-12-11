"""Compare actual v6i other boxes, V1.2 states, and EPRI_v11 good boxes."""
import csv
import json
import re
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'runs/train/IDID_other_good_comparison-local'
FIG = ROOT / 'docs/dataset-audit/figures/IDID_other_good_comparison'
OUT.mkdir(parents=True, exist_ok=True)
FIG.mkdir(parents=True, exist_ok=True)
FONT = '/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc'
T = Image.Transpose
OPS = [None, T.FLIP_LEFT_RIGHT, T.FLIP_TOP_BOTTOM, T.ROTATE_180,
       T.TRANSPOSE, T.TRANSVERSE, T.ROTATE_90, T.ROTATE_270]


def key(s):
    return re.sub('[^a-z0-9]', '', s.lower())


def stem(p):
    return re.sub(r'_(jpg|jpeg|png)$', '', p.stem.split('.rf.')[0], flags=re.I)


def rgb(p, size=640):
    with Image.open(p) as im:
        return im.convert('RGB').resize((size, size))


def vector(im):
    a = np.asarray(im.convert('L').resize((64, 64)), dtype=np.float32).ravel()
    a -= a.mean()
    return a / max(float(np.linalg.norm(a)), 1e-9)


def transform(im, op):
    return im if op is None else im.transpose(op)


def transform_box(b, op):
    def point(x, y):
        return {
            None: (x, y), T.FLIP_LEFT_RIGHT: (1-x, y),
            T.FLIP_TOP_BOTTOM: (x, 1-y), T.ROTATE_180: (1-x, 1-y),
            T.TRANSPOSE: (y, x), T.TRANSVERSE: (1-y, 1-x),
            T.ROTATE_90: (y, 1-x), T.ROTATE_270: (1-y, x),
        }[op]
    corners = [point(x, y) for x in (b[0], b[2]) for y in (b[1], b[3])]
    xs, ys = zip(*corners)
    return [min(xs), min(ys), max(xs), max(ys)]


def yolo(p):
    boxes = []
    for i, line in enumerate(p.read_text().splitlines(), 1):
        if not line.strip():
            continue
        c, x, y, w, h = map(float, line.split())
        boxes.append((i, int(c), [x-w/2, y-h/2, x+w/2, y+h/2]))
    return boxes


def iou(a, b):
    inter = max(0, min(a[2], b[2])-max(a[0], b[0])) * max(0, min(a[3], b[3])-max(a[1], b[1]))
    union = (a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - inter
    return inter / union if union else 0


def matches(a, b):
    """One-to-one matches; fail instead of silently reusing a target box."""
    result = []
    used = set()
    for ai, _, ab in a:
        score, bi, bc, bb = max((iou(ab, bb), bi, bc, bb) for bi, bc, bb in b)
        assert bi not in used, (ai, bi)
        used.add(bi)
        result.append((ai, ab, bi, bc, bb, score))
    return result


raw_root = ROOT / 'datasets/IDID_V1.2/Train_IDID_V1.2/Train'
raw = json.loads((raw_root / 'labels_v1.2.json').read_text())
raw_by_key = {key(Path(r['filename']).stem): r for r in raw}
exports = {}
for split in ('train', 'valid', 'test'):
    for p in (ROOT / 'datasets/IDID_v6i' / split / 'labels').glob('*.txt'):
        exports.setdefault(key(stem(p)), []).append(p)

# Use every unmirrored original with the source state; do not hardcode ten names.
sources = []
for r in raw:
    name = Path(r['filename']).stem
    if name.endswith(('h', 'v', 'd')):
        continue
    if any('notbroken-notflashed' in o.get('conditions', {}) for o in r['Labels']['objects']):
        sources.append(r)
sources.sort(key=lambda r: r['filename'])
print('Unmirrored original photos:', len(sources), flush=True)

epri_files = sorted(p for s in ('train', 'valid', 'test')
                    for p in (ROOT / 'datasets/EPRI_v11' / s / 'images').glob('*')
                    if p.suffix.lower() in ('.jpg', '.jpeg', '.png'))
epri_matrix = []
epri_index = []
for p in epri_files:
    im = rgb(p, 64)
    for op in OPS:
        epri_matrix.append(vector(transform(im, op)))
        epri_index.append((p, op))
epri_matrix = np.stack(epri_matrix)
rows = []
photo_rows = []
examples = []
for r in sources:
    original_path = raw_root / 'Images' / r['filename']
    original_image = rgb(original_path)
    target = vector(original_image)
    candidates = exports.get(key(Path(r['filename']).stem), [])
    assert candidates, r['filename']
    corr_v6, label_path = max((float(vector(rgb(p.parent.parent / 'images' / (p.stem+'.jpg'))) @ target), p) for p in candidates)
    assert corr_v6 > .995, (r['filename'], corr_v6)
    v6_image = rgb(label_path.parent.parent / 'images' / (label_path.stem+'.jpg'))
    with Image.open(original_path) as im:
        w, h = im.size
    original_boxes = []
    for i, obj in enumerate(r['Labels']['objects'], 1):
        if 'notbroken-notflashed' in obj.get('conditions', {}):
            x, y, bw, bh = obj['bbox']
            original_boxes.append((i, 'notbroken-notflashed', [x/w, y/h, (x+bw)/w, (y+bh)/h]))
    v6_boxes = [b for b in yolo(label_path) if b[1] == 4]
    assert len(original_boxes) == len(v6_boxes), r['filename']
    raw_matches = matches(v6_boxes, original_boxes)
    scores = epri_matrix @ target
    best = int(np.argmax(scores))
    epri_path, op = epri_index[best]
    corr_epri = float(scores[best])
    assert corr_epri > .995, (r['filename'], corr_epri)
    epri_label = epri_path.parent.parent / 'labels' / (epri_path.stem+'.txt')
    epri_boxes = [(i, c, transform_box(b, op)) for i, c, b in yolo(epri_label)]
    epri_matches = matches(v6_boxes, epri_boxes)
    selected_epri = []
    for m, e in zip(raw_matches, epri_matches):
        vi, vb, ri, rc, rb, raw_iou = m
        _, _, ei, ec, eb, epri_iou = e
        rows.append(dict(original_photo=r['filename'], original_object_index=ri,
                         original_state=rc, project_merged_class='good',
                         v6_label=str(label_path.relative_to(ROOT)), v6_line=vi, v6_class='other',
                         source_box_iou=raw_iou, source_image_corr=corr_v6,
                         epri_label=str(epri_label.relative_to(ROOT)), epri_line=ei,
                         epri_class=['broken', 'flash', 'good', 'string'][ec],
                         epri_box_iou=epri_iou, epri_image_corr=corr_epri,
                         epri_alignment='identity' if op is None else op.name))
        selected_epri.append((ei, ec, eb))
    photo_rows.append(dict(photo=r['filename'], boxes=len(v6_boxes),
                           epri_image=str(epri_path.relative_to(ROOT)),
                           minimum_source_iou=min(m[-1] for m in raw_matches),
                           minimum_epri_iou=min(m[-1] for m in epri_matches),
                           all_actual_epri_good=all(m[3] == 2 for m in epri_matches)))
    examples.append((r['filename'], original_image, original_boxes, v6_image, v6_boxes,
                     transform(rgb(epri_path), op), selected_epri))
    print(photo_rows[-1], flush=True)

for name, records in [('box_matches.csv', rows), ('photo_matches.csv', photo_rows)]:
    with (OUT/name).open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)

font = lambda n: ImageFont.truetype(FONT, n)
colors = ['#e54ac9', '#ff8c00', '#00ce70']


def panel(im, boxes, color, label, size=480):
    im = im.resize((size, size)).copy()
    d = ImageDraw.Draw(im)
    for index, (_, _, b) in enumerate(boxes, 1):
        coords = tuple(v*size for v in b)
        d.rectangle(coords, outline=color, width=3)
        x, y = coords[:2]
        text = f'{label} {index}'
        bounds = d.textbbox((x, max(0, y-22)), text, font=font(16))
        d.rectangle(bounds, fill='#141c29')
        d.text((x, max(0, y-22)), text, font=font(16), fill=color)
    return im


def figure(items, path):
    canvas = Image.new('RGB', (1500, 145+555*len(items)), '#101827')
    d = ImageDraw.Draw(canvas)
    d.text((20, 12), '同一照片逐框对照：V1.2 原始状态 → v6i other → EPRI_v11 实际 good', font=font(25), fill='white')
    headings = ['V1.2：notbroken-notflashed', 'IDID_v6i：other（类别 4）', 'EPRI_v11：good（类别 2）']
    for j, heading in enumerate(headings):
        d.text((20+j*500, 65), heading, font=font(21), fill=colors[j])
    for i, (name, raw_im, raw_b, v6_im, v6_b, epri_im, epri_b) in enumerate(items):
        y = 110+i*555
        for j, (im, boxes, label) in enumerate([(raw_im, raw_b, 'raw'), (v6_im, v6_b, 'other'), (epri_im, epri_b, 'good')]):
            canvas.paste(panel(im, boxes, colors[j], label), (10+j*500, y))
        d.text((20, y+488), f'{name}  |  对应框数：{len(v6_b)}  |  仅显示本次核对的目标框', font=font(22), fill='white')
    d.text((20, canvas.height-35), 'good 为项目四类版本的名称；第一列保留 V1.2 原始 conditions 字段。图像已对齐方向。', font=font(19), fill='#b6c3d5')
    canvas.save(path)


figure(examples[:3], FIG/'examples.png')
for i in range(0, len(examples), 5):
    figure(examples[i:i+5], FIG/f'all_{i//5+1}.png')
summary = dict(original_photos=len(sources), source_boxes=len(rows),
               source_states=sorted(set(r['original_state'] for r in rows)),
               actual_epri_classes=sorted(set(r['epri_class'] for r in rows)),
               minimum_source_iou=min(r['source_box_iou'] for r in rows),
               minimum_epri_iou=min(r['epri_box_iou'] for r in rows),
               minimum_source_image_corr=min(r['source_image_corr'] for r in rows),
               minimum_epri_image_corr=min(r['epri_image_corr'] for r in rows),
               meaning='Exact local annotation comparison, not a claim about official naming conventions.')
(OUT/'summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2))
print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
assert all(r['source_box_iou'] > .95 for r in rows)
assert all(r['epri_class'] == 'good' and r['epri_box_iou'] > .95 for r in rows)
