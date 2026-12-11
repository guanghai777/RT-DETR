"""Create an independent four-class IDID_v6i derivative with an audit trail."""
import argparse
import ast
import csv
import hashlib
import json
import math
import re
import shutil
from collections import Counter
from pathlib import Path

NAMES = ['damage', 'explosion', 'flashover', 'insulator']
IMAGE_SUFFIXES = {'.jpg', '.jpeg', '.png', '.bmp', '.webp', '.tif', '.tiff'}


def sha256(path):
    digest = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def labels(path):
    rows = []
    for line in path.read_text().splitlines(keepends=True):
        if not line.strip():
            continue
        fields = line.split()
        if len(fields) != 5 or fields[0] not in {'0', '1', '2', '3', '4'}:
            raise ValueError(f'Invalid label: {path}: {line!r}')
        coords = list(map(float, fields[1:]))
        if not all(math.isfinite(v) and 0 <= v <= 1 for v in coords) or min(coords[2:]) <= 0:
            raise ValueError(f'Invalid box: {path}: {line!r}')
        rows.append((int(fields[0]), line))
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
        raise ValueError('Destination must be separate from the source dataset.')
    source_config = source / 'data.yaml'
    config = source_config.read_text()
    if ast.literal_eval(re.search(r'^names:\s*(\[.*\])', config, re.M).group(1)) != NAMES + ['other']:
        raise ValueError('Unexpected source class order.')
    config_hash = sha256(source_config)
    plan = []
    for split in ('train', 'valid', 'test'):
        images = {p.stem: p for p in (source/split/'images').iterdir() if p.suffix.lower() in IMAGE_SUFFIXES}
        label_files = {p.stem: p for p in (source/split/'labels').glob('*.txt')}
        image_count = sum(p.suffix.lower() in IMAGE_SUFFIXES for p in (source/split/'images').iterdir())
        if len(images) != image_count or images.keys() != label_files.keys():
            raise ValueError(f'{split}: duplicate image stems or unmatched images and labels.')
        for name, label in sorted(label_files.items()):
            rows = labels(label)
            kept = [(c, line) for c, line in rows if c != 4]
            removed = sum(c == 4 for c, _ in rows)
            # Preserve pre-existing background images; drop only originally other-only images.
            drop = bool(removed and not kept)
            plan.append((split, images[name], label, rows, kept, removed, drop, sha256(label)))
    audit.mkdir(parents=True)
    destination.mkdir(parents=True)
    manifest = []
    split_stats = {}
    for split in ('train', 'valid', 'test'):
        (destination/split/'images').mkdir(parents=True)
        (destination/split/'labels').mkdir(parents=True)
        before, after = Counter(), Counter()
        stats = dict(source_images=0, output_images=0, removed_other_only_images=0,
                     modified_label_files=0, removed_other_boxes=0)
        for s, image, label, rows, kept, removed, drop, label_hash in plan:
            if s != split:
                continue
            stats['source_images'] += 1
            stats['removed_other_boxes'] += removed
            before.update(c for c, _ in rows)
            image_hash = sha256(image)
            record = dict(split=split, image=image.name, label=label.name,
                          action='drop_other_only' if drop else 'filter_other' if removed else 'copy',
                          removed_other_boxes=removed, retained_boxes=len(kept),
                          source_image_sha256=image_hash, source_label_sha256=label_hash,
                          output_image_sha256='', output_label_sha256='')
            if drop:
                stats['removed_other_only_images'] += 1
            else:
                output_image = destination/split/'images'/image.name
                output_label = destination/split/'labels'/label.name
                shutil.copy2(image, output_image)
                if removed:
                    output_label.write_text(''.join(line for _, line in kept))
                    stats['modified_label_files'] += 1
                else:
                    shutil.copy2(label, output_label)
                record['output_image_sha256'] = sha256(output_image)
                record['output_label_sha256'] = sha256(output_label)
                assert record['output_image_sha256'] == image_hash
                assert output_image.stat().st_ino != image.stat().st_ino, 'Images must be independent copies.'
                expected = b''.join(line.encode() for _, line in kept) if removed else label.read_bytes()
                assert output_label.read_bytes() == expected
                assert all(c in range(4) for c, _ in labels(output_label))
                after.update(c for c, _ in kept)
                stats['output_images'] += 1
            assert sha256(label) == label_hash, 'Source label changed.'
            manifest.append(record)
        stats.update(source_boxes_by_class=dict(sorted(before.items())), output_boxes_by_class=dict(sorted(after.items())),
                     source_boxes=sum(before.values()), output_boxes=sum(after.values()))
        split_stats[split] = stats
        print(split, json.dumps(stats, ensure_ascii=False), flush=True)
    for p in source.glob('README*.txt'):
        shutil.copy2(p, destination/p.name)
    (destination/'classes.txt').write_text('\n'.join(NAMES) + '\n')
    (destination/'data.yaml').write_text(
        '# Derived from IDID_v6i: remove class 4 (other) and other-only images.\n'
        'train: train/images\nval: valid/images\ntest: test/images\n\nnc: 4\n'
        f'names: {NAMES!r}\n')
    summary = dict(source=str(source), destination=str(destination), class_names=NAMES,
                   original_class_ids_preserved=True, source_config_sha256=config_hash,
                   image_copy_method='independent copies; verified all SHA256 hashes',
                   splits=split_stats, source_unchanged=True,
                   source_readmes='Copied for provenance; their statistics describe the upstream export.')
    assert sha256(source_config) == config_hash
    for _, _, p, _, _, _, _, digest in plan:
        assert sha256(p) == digest
    (destination/'DERIVATION.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2) + '\n')
    (audit/'summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2) + '\n')
    with (audit/'manifest.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(manifest[0]))
        writer.writeheader()
        writer.writerows(manifest)
    print('Verified: original labels/config preserved, copied images match SHA256, output labels contain only classes 0-3.', flush=True)


if __name__ == '__main__':
    main()
