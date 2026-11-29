#!/usr/bin/env python3
"""Repair INSULATOR FAULTS DETECTION VOC-to-YOLO labels.

Run from any directory:
  python scripts/repair_insulator_labels.py
  python scripts/repair_insulator_labels.py --apply
  python scripts/repair_insulator_labels.py --classes 5 --apply

Default: audit only. Original images/XML/TXT are never modified.
Out-of-bounds VOC boxes are clamped to image bounds unless --strict is set.
The derived dataset preserves the repository's existing split mapping.
Python 3.8+; standard library only.
"""
import argparse
from collections import Counter
import json
import math
from pathlib import Path
import shutil
import tempfile
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parents[1]
CLASSES = (
    "insulator", "110_two_hight_glass", "broken_disc", "Glass_Dirty",
    "Glass_Loss", "pollution-flashover", "Polyme_Dirty",
)
EXCLUDED = {"110_two_hight_glass", "Polyme_Dirty"}
SPLITS = ("train", "val", "test")
EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
EXPECTED = dict(zip(CLASSES, (1830, 264, 1092, 501, 171, 2448, 455)))


def indexed(folder, extensions):
    if not folder.is_dir():
        raise ValueError(f"Missing directory: {folder}")
    result = {}
    for p in sorted(folder.rglob("*")):
        if p.is_file() and p.suffix.lower() in extensions:
            key = p.relative_to(folder).with_suffix("").as_posix()
            if key in result:
                raise ValueError(f"Duplicate stem: {p} and {result[key]}")
            result[key] = p
    return result


def number(node, tag):
    value = float(node.findtext(tag, "nan"))
    if not math.isfinite(value):
        raise ValueError(f"Missing or invalid {tag}")
    return value


def parse_xml(path, strict=False):
    root = ET.parse(path).getroot()
    size = root.find("size")
    if size is None:
        raise ValueError(f"{path}: missing size")
    w, h = number(size, "width"), number(size, "height")
    if w <= 0 or h <= 0:
        raise ValueError(f"{path}: invalid image size")
    objects = []
    clamped = 0
    for obj in root.findall("object"):
        name = (obj.findtext("name") or "").strip()
        if name == "broken disc":
            name = "broken_disc"
        if name not in CLASSES:
            raise ValueError(f"{path}: unknown class {name!r}")
        box = obj.find("bndbox")
        if box is None:
            raise ValueError(f"{path}: missing bndbox for {name}")
        # Use the existing VOC bbox, not the optional segmentation polygon.
        # Treat coordinates as continuous pixel-edge coordinates.
        x1, y1, x2, y2 = (number(box, t) for t in
                           ("xmin", "ymin", "xmax", "ymax"))
        if not (0 <= x1 < x2 <= w and 0 <= y1 < y2 <= h):
            if strict:
                raise ValueError(f"{path}: invalid/out-of-bounds bbox "
                                 f"{(x1, y1, x2, y2)} for {(w, h)}")
            # Roboflow v1 has boxes that overflow by one pixel (e.g. 641 on
            # a 640px image). Clamp to the image edge; log the count.
            clamped += 1
            x1, x2 = min(max(x1, 0.0), w), min(max(x2, 0.0), w)
            y1, y2 = min(max(y1, 0.0), h), min(max(y2, 0.0), h)
        if not (0 <= x1 < x2 <= w and 0 <= y1 < y2 <= h):
            raise ValueError(f"{path}: degenerate bbox after clamping "
                             f"{(x1, y1, x2, y2)} for {(w, h)}")
        coords = ((x1 + x2) / (2 * w), (y1 + y2) / (2 * h),
                  (x2 - x1) / w, (y2 - y1) / h)
        objects.append((name, coords))
    return objects, clamped


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", type=Path, default=ROOT / "datasets/insulator")
    p.add_argument("--output", type=Path)
    p.add_argument("--classes", type=int, choices=(7, 5), default=7)
    p.add_argument("--apply", action="store_true", help="Write derived dataset")
    p.add_argument("--strict", action="store_true",
                   help="Fail on out-of-bounds bbox instead of clamping")
    p.add_argument("--allow-other-counts", action="store_true",
                   help="Accept a source version different from documented v1")
    args = p.parse_args()
    source = args.source.resolve()
    output = (args.output or ROOT / "datasets" /
              f"insulator-{args.classes}cls-fixed").resolve()
    if output == source or source in output.parents or output in source.parents:
        p.error("Output must be separate from source")
    names = tuple(n for n in CLASSES if args.classes == 7 or n not in EXCLUDED)
    ids = {name: i for i, name in enumerate(names)}
    original = Counter()
    retained = Counter()
    records = []
    stats = {}
    for split in SPLITS:
        image_dir = source / "images" / split
        label_dir = source / "labels" / split
        images = indexed(image_dir, EXTENSIONS)
        xmls = indexed(label_dir, {".xml"})
        if not images:
            raise ValueError(f"{split}: no images")
        if images.keys() != xmls.keys():
            missing = sorted(images.keys() - xmls.keys())
            orphan = sorted(xmls.keys() - images.keys())
            raise ValueError(f"{split}: missing XML={missing[:10]}, "
                             f"orphan XML={orphan[:10]}")
        before, after = Counter(), Counter()
        dropped, mixed, clamped = 0, 0, 0
        for key, img in images.items():
            objects, clamped_n = parse_xml(xmls[key], strict=args.strict)
            clamped += clamped_n
            before.update(n for n, _ in objects)
            kept = [(n, b) for n, b in objects if n in ids]
            if objects and not kept:
                dropped += 1
                continue
            if len(kept) != len(objects):
                mixed += 1
            after.update(n for n, _ in kept)
            rows = [str(ids[n]) + " " + " ".join(f"{v:.8f}" for v in b)
                    for n, b in kept]
            records.append((split, img, img.relative_to(image_dir), key, rows))
        original.update(before)
        retained.update(after)
        stats[split] = {
            "source_images": len(images), "kept_images": len(images) - dropped,
            "dropped_images": dropped, "mixed_images": mixed,
            "clamped_objects": clamped,
            "source_objects": dict(before), "kept_objects": dict(after),
        }
    total_images = sum(v["source_images"] for v in stats.values())
    report = {
        "source": str(source), "output": str(output), "classes": list(names),
        "source_images": total_images, "kept_images": len(records),
        "source_objects": dict(original), "kept_objects": dict(retained),
        "source_total_objects": sum(original.values()),
        "kept_total_objects": sum(retained.values()),
        "clamped_objects": sum(v["clamped_objects"] for v in stats.values()),
        "strict": args.strict,
        "splits": stats,
        "split_mapping": {"train": "train", "val": "test", "test": "val"},
        "note": ("No deduplication or parent-box addition performed. "
                 "Out-of-bounds bboxes are clamped unless --strict is set."),
    }
    print(json.dumps(report, ensure_ascii=False, indent=2))
    if not args.allow_other_counts and (
        total_images != 2828 or dict(original) != EXPECTED
    ):
        raise ValueError("Source differs from documented 2828-image/6761-object "
                         "version; inspect counts before using --allow-other-counts")
    if not args.allow_other_counts and args.classes == 5 and (
        len(records) != 2175 or sum(retained.values()) != 6042
    ):
        raise ValueError("Unexpected five-class counts; inspect the audit")
    if not args.apply:
        print("Audit only; no files written. Add --apply to create dataset.")
        return
    if output.exists():
        raise FileExistsError(f"Output already exists: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix=".insulator-repair-", dir=output.parent))
    try:
        for split in SPLITS:
            (stage / "images" / split).mkdir(parents=True)
            (stage / "labels" / split).mkdir(parents=True)
        for split, img, relative, key, rows in records:
            dest = stage / "images" / split / relative
            label = stage / "labels" / split / (key + ".txt")
            dest.parent.mkdir(parents=True, exist_ok=True)
            label.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(img, dest)
            label.write_text("\n".join(rows) + ("\n" if rows else ""),
                             encoding="utf-8")
        # Explicit absolute dataset path avoids Ultralytics path ambiguity.
        yaml = (
            "path: " + json.dumps(str(output), ensure_ascii=False) + "\n"
            "train: images/train\nval: images/test\ntest: images/val\n"
            f"nc: {len(names)}\n"
            "names: " + json.dumps(list(names), ensure_ascii=False) + "\n"
        )
        (stage / "data.yaml").write_text(yaml, encoding="utf-8")
        (stage / "repair_report.json").write_text(
            json.dumps(report, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8")
        # Verify generated label counts independently before publishing.
        check = Counter()
        for label in (stage / "labels").rglob("*.txt"):
            for row in label.read_text(encoding="utf-8").splitlines():
                fields = row.split()
                if len(fields) != 5:
                    raise ValueError(f"Invalid YOLO row in {label}")
                idx = int(fields[0])
                if not 0 <= idx < len(names):
                    raise ValueError(f"Invalid class ID in {label}")
                check[names[idx]] += 1
        if check != retained:
            raise ValueError("Generated label counts differ from XML counts")
        if output.exists():
            raise FileExistsError(f"Output already exists: {output}")
        stage.rename(output)
    finally:
        if stage.exists():
            shutil.rmtree(stage)
    print(f"Created: {output}")
    print(f"Training config: {output / 'data.yaml'}")


if __name__ == "__main__":
    main()
