"""Select images containing IDID_v6i other and draw every labeled class."""
import argparse
import ast
import csv
import hashlib
import json
import math
import re
from collections import Counter
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

NAMES = ['damage', 'explosion', 'flashover', 'insulator', 'other']
COLORS = ['#b16cff', '#ff9500', '#ffdf36', '#00cfff', '#ff3030']
SUFFIXES = {'.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff', '.webp'}
FONT = '/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf'


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_boxes(path):
    boxes = []
    for index, line in enumerate(path.read_text().splitlines(), 1):
        fields = line.split()
        if not fields:
            continue
        if len(fields) != 5 or fields[0] not in {'0', '1', '2', '3', '4'}:
            raise ValueError(f'Invalid annotation: {path}:{index}')
        c = int(fields[0])
        xywh = list(map(float, fields[1:]))
        if not all(math.isfinite(v) and 0 <= v <= 1 for v in xywh) or min(xywh[2:]) <= 0:
            raise ValueError(f'Invalid box: {path}:{index}')
        boxes.append((index, c, xywh))
    return boxes


def write_csv(path, rows):
    with path.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--audit-dir', type=Path, required=True)
    args = parser.parse_args()
    source, output, audit = args.source.resolve(), args.output.resolve(), args.audit_dir.resolve()
    if output.exists() or audit.exists():
        raise FileExistsError('Output and audit directory must both be new.')
    names = ast.literal_eval(re.search(r'^names:\s*(\[.*\])', (source/'data.yaml').read_text(), re.M).group(1))
    assert names == NAMES
    jobs = []
    for split in ('train', 'valid', 'test'):
        files = [p for p in (source/split/'images').iterdir() if p.suffix.lower() in SUFFIXES]
        images = {p.stem: p for p in files}
        assert len(images) == len(files), f'Duplicate image stems in {split}'
        for label in sorted((source/split/'labels').glob('*.txt')):
            boxes = read_boxes(label)
            if any(c == 4 for _, c, _ in boxes):
                jobs.append((split, images[label.stem], label, boxes))
    if not jobs:
        raise ValueError('No images containing other were found.')
    output.mkdir(parents=True)
    audit.mkdir(parents=True)
    font = ImageFont.truetype(FONT, 13)
    small = ImageFont.truetype(FONT, 12)
    image_rows, box_rows = [], []
    counts = Counter()
    splits = {}
    for split, image, label, boxes in jobs:
        source_image_hash, source_label_hash = digest(image), digest(label)
        with Image.open(image) as im:
            original = im.convert('RGB')
        w, h = original.size
        # An extra footer holds the legend without covering source pixels.
        canvas = Image.new('RGB', (w, h+58), '#121b29')
        canvas.paste(original, (0, 0))
        draw = ImageDraw.Draw(canvas)
        coordinates = {}
        for index, c, (x, y, bw, bh) in boxes:
            x1, y1 = max(0, round((x-bw/2)*w)), max(0, round((y-bh/2)*h))
            x2, y2 = min(w-1, round((x+bw/2)*w)), min(h-1, round((y+bh/2)*h))
            coordinates[index] = (x1, y1, x2, y2)
        # Draw parent/string boxes first and keep other visible on top.
        for index, c, xywh in sorted(boxes, key=lambda b: (b[1] == 4, -b[2][2]*b[2][3])):
            draw.rectangle(coordinates[index], outline=COLORS[c], width=3 if c == 4 else 2)
        for index, c, xywh in sorted(boxes, key=lambda b: (b[1] == 4, -b[2][2]*b[2][3])):
            x1, y1, _, _ = coordinates[index]
            text = f'{NAMES[c]} #{index}'
            bounds = draw.textbbox((0, 0), text, font=font)
            tw, th = bounds[2]-bounds[0]+6, bounds[3]-bounds[1]+4
            tx, ty = max(0, min(x1, w-tw)), max(0, y1-th)
            draw.rectangle((tx, ty, tx+tw, ty+th), fill='#121b29')
            draw.text((tx+3, ty+2-bounds[1]), text, fill=COLORS[c], font=font)
        per_class = Counter(c for _, c, _ in boxes)
        draw.text((8, h+5), f'{split} | {image.name.split(".rf.")[0]} | boxes={len(boxes)} | other={per_class[4]}', font=small, fill='white')
        for c, name in enumerate(NAMES):
            x = 8+c*(w//5)
            draw.rectangle((x, h+32, x+9, h+41), fill=COLORS[c])
            draw.text((x+14, h+29), f'{name}: {per_class[c]}', font=small, fill=COLORS[c])
        target = output/f'{split}__{image.stem}.png'
        canvas.save(target)
        with Image.open(target) as check:
            assert check.size == (w, h+58)
            check.verify()
        assert digest(image) == source_image_hash and digest(label) == source_label_hash
        image_rows.append(dict(split=split, source_image=str(image), source_label=str(label),
                               output_image=str(target), boxes=len(boxes), other_boxes=per_class[4],
                               source_image_sha256=source_image_hash, source_label_sha256=source_label_hash,
                               output_image_sha256=digest(target)))
        for index, c, (x, y, bw, bh) in boxes:
            x1, y1, x2, y2 = coordinates[index]
            box_rows.append(dict(output_image=target.name, source_label=str(label), label_line=index,
                                 class_id=c, class_name=NAMES[c], color=COLORS[c],
                                 x_center=x, y_center=y, width=bw, height=bh,
                                 x1_pixel=x1, y1_pixel=y1, x2_pixel=x2, y2_pixel=y2))
        counts.update(per_class)
        stats = splits.setdefault(split, dict(images=0, boxes=0, other_boxes=0))
        stats['images'] += 1
        stats['boxes'] += len(boxes)
        stats['other_boxes'] += per_class[4]
    write_csv(audit/'images.csv', image_rows)
    write_csv(audit/'boxes.csv', box_rows)
    summary = dict(source=str(source), output=str(output), images=len(jobs),
                   boxes=sum(counts.values()), other_boxes=counts[4],
                   class_box_counts={NAMES[c]: counts[c] for c in range(5)},
                   splits=splits, colors=dict(zip(NAMES, COLORS)),
                   output_format='PNG; original pixels at original scale with 58px legend footer',
                   numbering='One-based line number in the source YOLO label file',
                   source_files_unchanged=True)
    (audit/'summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2)+'\n')
    assert len(list(output.glob('*.png'))) == len(jobs)
    assert len(box_rows) == sum(counts.values())
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == '__main__':
    main()
