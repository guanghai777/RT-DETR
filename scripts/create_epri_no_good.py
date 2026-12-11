"""Copy EPRI_v11_mirror4 into a three-class dataset with good removed."""
import argparse
import csv
import hashlib
import json
import math
import re
import shutil
from collections import Counter
from pathlib import Path

SOURCE_NAMES = ['broken', 'flash', 'good', 'string']
NAMES = ['broken', 'flash', 'string']
CLASS_MAP = {0: 0, 1: 1, 3: 2}
EXTENSIONS = {'.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff', '.webp'}


def sha256(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1024*1024), b''):
            h.update(chunk)
    return h.hexdigest()


def read_labels(path):
    rows = []
    for line in path.read_text().splitlines():
        fields = line.split()
        if not fields:
            continue
        if len(fields) != 5 or fields[0] not in {'0', '1', '2', '3'}:
            raise ValueError(f'Invalid annotation: {path}: {line!r}')
        values = list(map(float, fields[1:]))
        if not all(math.isfinite(v) and 0 <= v <= 1 for v in values) or min(values[2:]) <= 0:
            raise ValueError(f'Invalid box: {path}: {line!r}')
        rows.append((int(fields[0]), fields[1:]))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--destination', type=Path, required=True)
    parser.add_argument('--audit-dir', type=Path, required=True)
    args = parser.parse_args()
    source, destination, audit = args.source.resolve(), args.destination.resolve(), args.audit_dir.resolve()
    if destination.exists() or audit.exists():
        raise FileExistsError('Destination and audit directory must both be new.')
    if source == destination or source in destination.parents:
        raise ValueError('Destination must be separate from source.')
    cfg = source/'data.yaml'
    source_config_hash = sha256(cfg)
    raw_names = re.search(r'^names:\s*\[(.*?)\]', cfg.read_text(), re.M).group(1)
    assert [n.strip().strip("'\"") for n in raw_names.split(',')] == SOURCE_NAMES
    jobs = []
    for split in ('train', 'valid', 'test'):
        images = [p for p in (source/split/'images').iterdir() if p.suffix.lower() in EXTENSIONS]
        image_map = {p.stem: p for p in images}
        label_map = {p.stem: p for p in (source/split/'labels').glob('*.txt')}
        assert len(images) == len(image_map) and image_map.keys() == label_map.keys(), split
        for name, label in sorted(label_map.items()):
            rows = read_labels(label)
            kept = [(CLASS_MAP[c], fields) for c, fields in rows if c != 2]
            jobs.append((split, image_map[name], label, rows, kept, sha256(label)))
    destination.mkdir(parents=True)
    audit.mkdir(parents=True)
    manifests = []
    summary = dict(source=str(source), destination=str(destination),
                   source_names=SOURCE_NAMES, names=NAMES, removed_class={'id': 2, 'name': 'good'},
                   class_id_mapping=CLASS_MAP, image_policy='Keep all images and original split membership',
                   image_copy_method='Independent copies verified by SHA256', splits={})
    for split in ('train', 'valid', 'test'):
        for subdir in ('images', 'labels'):
            (destination/split/subdir).mkdir(parents=True)
        before, after = Counter(), Counter()
        stats = dict(images=0, source_empty_labels=0, output_empty_labels=0, good_only_images=0,
                     removed_good_boxes=0, labels_with_good_removed=0)
        for s, image, label, rows, kept, label_hash in jobs:
            if s != split:
                continue
            image_hash = sha256(image)
            dst_image = destination/split/'images'/image.name
            dst_label = destination/split/'labels'/label.name
            shutil.copy2(image, dst_image)
            text = ''.join(' '.join([str(c), *fields])+'\n' for c, fields in kept)
            dst_label.write_text(text)
            assert sha256(dst_image) == image_hash
            assert dst_image.stat().st_ino != image.stat().st_ino
            assert dst_label.read_text() == text
            actual = read_labels(dst_label)
            assert actual == kept and all(c in range(3) for c, _ in actual)
            # Coordinates are copied verbatim; only class IDs are filtered/remapped.
            assert [fields for _, fields in actual] == [fields for c, fields in rows if c != 2]
            before.update(c for c, _ in rows)
            after.update(c for c, _ in kept)
            removed = sum(c == 2 for c, _ in rows)
            stats['images'] += 1
            stats['source_empty_labels'] += not rows
            stats['output_empty_labels'] += not kept
            stats['good_only_images'] += bool(rows and not kept)
            stats['removed_good_boxes'] += removed
            stats['labels_with_good_removed'] += bool(removed)
            assert sha256(label) == label_hash
            manifests.append(dict(split=split, image=image.name, label=label.name,
                                  source_boxes=len(rows), removed_good_boxes=removed, output_boxes=len(kept),
                                  source_image_sha256=image_hash, output_image_sha256=sha256(dst_image),
                                  source_label_sha256=label_hash, output_label_sha256=sha256(dst_label)))
        stats.update(source_class_box_counts={SOURCE_NAMES[c]: before[c] for c in range(4)},
                     output_class_box_counts={NAMES[c]: after[c] for c in range(3)},
                     source_boxes=sum(before.values()), output_boxes=sum(after.values()))
        summary['splits'][split] = stats
        print(split, json.dumps(stats, ensure_ascii=False), flush=True)
    (destination/'classes.txt').write_text('\n'.join(NAMES)+'\n')
    (destination/'data.yaml').write_text(
        '# Derived from EPRI_v11_mirror4: remove good; remap string from 3 to 2.\n'
        'train: train/images\nval: valid/images\ntest: test/images\nnc: 3\n'
        f'names: {NAMES!r}\n')
    provenance = destination/'source_provenance'
    provenance.mkdir()
    for filename in ('augmentation_report.json', 'manifest.csv', 'data.yaml'):
        if (source/filename).is_file():
            shutil.copy2(source/filename, provenance/filename)
    summary['source_provenance'] = 'Original metadata in source_provenance describes the source four-class dataset.'
    assert sha256(cfg) == source_config_hash
    assert all(sha256(p) == h for _, _, p, _, _, h in jobs)
    summary.update(source_config_sha256=source_config_hash, source_labels_and_config_unchanged=True)
    for target in (audit/'summary.json', destination/'DERIVATION.json'):
        target.write_text(json.dumps(summary, ensure_ascii=False, indent=2)+'\n')
    with (audit/'manifest.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(manifests[0]))
        writer.writeheader()
        writer.writerows(manifests)
    print('Verified: all images match SHA256; original labels/config preserved; output IDs are 0,1,2 and all retained coordinates are unchanged.', flush=True)


if __name__ == '__main__':
    main()
