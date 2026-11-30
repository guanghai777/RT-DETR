#!/usr/bin/env python3
"""Derive EPRI_v11_mirror4: train original + H/V/D; valid/test unchanged.

Requires Pillow. Default is read-only preflight; use --apply to write.
Run: python scripts/augment_epri_dataset.py --apply
If preflight identifies cross-split overlap, review before using
--exclude-train <relative image name> (repeatable). Never edits source.
"""
import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
import math
from pathlib import Path
import shutil
import tempfile
from PIL import Image, ImageChops, ImageOps, ImageStat

ROOT = Path(__file__).resolve().parents[1]
NAMES = ["broken", "flash", "good", "string"]
SPLITS = ("train", "valid", "test")
EXPECTED = {"train": (300, [225,437,2223,326]),
            "valid": (100, [70,204,1118,125]),
            "test": (88, [69,95,911,109])}
EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
TRANSFORMS = ("original", "h", "v", "d")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def source_id(path):
    # Roboflow: <original stem>_<extension>.rf.<hash>.jpg
    import re
    return re.sub(r"_(?:jpe?g|png|bmp|tiff?|webp)\.rf\..*$", "",
                  path.stem, flags=re.I).casefold()


def labels(path):
    rows = []
    for n, line in enumerate(path.read_text(encoding="utf-8-sig").splitlines(), 1):
        if not line.strip():
            continue
        v = line.split()
        if len(v) != 5:
            raise ValueError(f"{path}:{n}: expected five YOLO columns")
        c = int(v[0])
        x,y,w,h = map(float,v[1:])
        if not (0 <= c < len(NAMES) and all(math.isfinite(z) for z in (x,y,w,h))
                and w > 0 and h > 0 and x-w/2 >= -1e-6
                and y-h/2 >= -1e-6 and x+w/2 <= 1+1e-6
                and y+h/2 <= 1+1e-6):
            raise ValueError(f"{path}:{n}: invalid box")
        rows.append((c,x,y,w,h))
    return rows


def transform(rows, mode):
    return [(c, 1-x if mode in ("h","d") else x,
              1-y if mode in ("v","d") else y,w,h)
            for c,x,y,w,h in rows]


def pixels(im):
    return hashlib.sha256(f"{im.width}x{im.height}:".encode()
                          + im.convert("RGB").tobytes()).hexdigest()


def image_transform(im, mode):
    if mode == "h":
        return ImageOps.mirror(im)
    if mode == "v":
        return ImageOps.flip(im)
    if mode == "d":
        return ImageOps.flip(ImageOps.mirror(im))
    return im


def inventory(source):
    records = []
    for split in SPLITS:
        idir, ldir = source/split/"images", source/split/"labels"
        if not idir.is_dir() or not ldir.is_dir():
            raise ValueError(f"Missing images/labels: {split}")
        seen = set()
        counts = Counter()
        for ip in sorted(idir.rglob("*")):
            if not ip.is_file() or ip.suffix.lower() not in EXT:
                continue
            rel = ip.relative_to(idir)
            key = rel.with_suffix(".txt")
            if key in seen:
                raise ValueError(f"Duplicate stem: {ip}")
            seen.add(key)
            lp = ldir/key
            rows = labels(lp)
            counts.update(r[0] for r in rows)
            with Image.open(ip) as im:
                # YOLO coordinates must match the actual stored image orientation.
                if im.getexif().get(274,1) != 1:
                    raise ValueError(f"Nontrivial EXIF orientation: {ip}; review before augmentation")
                rgb = im.convert("RGB")
                # A low-resolution normalized comparison catches JPEG re-encoding,
                # but is only a candidate check, not proof of identical images.
                thumb = rgb.resize((64,64), Image.Resampling.LANCZOS)
                feats = {}
                for m in TRANSFORMS:
                    a = list(image_transform(thumb,m).tobytes())
                    mean = sum(a)/len(a)
                    norm = math.sqrt(sum((z-mean)**2 for z in a))
                    feats[m] = [(z-mean)/norm for z in a] if norm else None
                records.append(dict(split=split, rel=rel, ip=ip, lp=lp,
                                    rows=rows, size=rgb.size, sha=digest(ip),
                                    pixel=pixels(rgb), id=source_id(ip), feats=feats))
        actual_labels = {p.relative_to(ldir) for p in ldir.rglob("*.txt")}
        if actual_labels != seen:
            raise ValueError(f"{split}: orphan/missing label files")
        expected_n, expected_c = EXPECTED[split]
        if len(seen) != expected_n or [counts[i] for i in range(4)] != expected_c:
            raise ValueError(f"{split}: unexpected source counts: {len(seen)}, {dict(counts)}")
    return records


def overlaps(records):
    # Exhaustive cross-split comparison, including H/V/D variants.
    # NumPy is optional only for other scripts; required here for efficient checks.
    import numpy as np
    result = []
    for i, sa in enumerate(SPLITS):
        a = [r for r in records if r["split"] == sa]
        for sb in SPLITS[i+1:]:
            b = [r for r in records if r["split"] == sb]
            def matrix(rs, mode):
                return np.asarray([r["feats"][mode] or [0.0]*12288 for r in rs],
                                  dtype=np.float32)
            am = matrix(a, "original")
            scores = np.maximum.reduce([am @ matrix(b,m).T for m in TRANSFORMS])
            for ai, ar in enumerate(a):
                for bi, br in enumerate(b):
                    corr = float(scores[ai,bi])
                    same_id = ar["id"] == br["id"]
                    exact = ar["sha"] == br["sha"] or ar["pixel"] == br["pixel"]
                    if exact or same_id or corr >= .995:
                        result.append(dict(split_a=sa, image_a=ar["rel"].as_posix(),
                                           split_b=sb, image_b=br["rel"].as_posix(),
                                           same_id=same_id, exact=exact,
                                           corr=round(corr,7)))
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", type=Path, default=ROOT/"datasets/EPRI_v11")
    p.add_argument("--output", type=Path, default=ROOT/"datasets/EPRI_v11_mirror4")
    p.add_argument("--apply", action="store_true")
    p.add_argument("--exclude-train", action="append", default=[],
                   help="Explicitly exclude a reviewed train image, relative to train/images")
    p.add_argument("--allow-reviewed-overlap", action="store_true",
                   help="Proceed only after manually reviewing remaining candidates; record override")
    p.add_argument("--jpeg-quality", type=int, default=95,
                   help="JPEG quality for mirrored images (default: 95, 4:4:4)")
    args = p.parse_args()
    source, output = args.source.resolve(), args.output.resolve()
    if source == output or source in output.parents or output in source.parents:
        p.error("Output must be separate from source")
    if output.exists():
        p.error("Output already exists; choose another directory")
    records = inventory(source)
    train_names = {r["rel"].as_posix() for r in records if r["split"] == "train"}
    excluded = set(args.exclude_train)
    if not excluded <= train_names:
        p.error(f"Unknown excluded names: {excluded-train_names}")
    candidates = overlaps(records)
    kept = [r for r in records if not (r["split"] == "train" and r["rel"].as_posix() in excluded)]
    unresolved = [r for r in candidates if not
                  (r["split_a"] == "train" and r["image_a"] in excluded)]
    report = dict(source=str(source), output=str(output), names=NAMES,
                  excluded_train=sorted(excluded), cross_split_candidates=candidates,
                  unresolved_candidates=unresolved, reviewed_override=args.allow_reviewed_overlap,
                  mirror_format="JPEG", jpeg_quality=args.jpeg_quality, jpeg_subsampling="4:4:4",
                  note="Correlation and filename matches are candidates; no exhaustive scene/crop guarantee.",
                  splits={})
    for split in SPLITS:
        rs = [r for r in kept if r["split"] == split]
        factor = 4 if split == "train" else 1
        counts = Counter(c for r in rs for c,*_ in r["rows"])
        report["splits"][split] = dict(source_images=len(rs), images=len(rs)*factor,
                        instances=sum(counts.values())*factor,
                        class_counts={name: counts[i]*factor for i,name in enumerate(NAMES)})
    print(json.dumps(report, indent=2, ensure_ascii=False))
    if not args.apply:
        return
    if unresolved and not args.allow_reviewed_overlap:
        p.error("Cross-split candidates found. Review preflight report; explicitly exclude train duplicates or record a reviewed override.")
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".epri-mirror4-", dir=output.parent) as td:
        stage = Path(td)/"dataset"
        manifest = []
        max_mad = 0.0
        for r in kept:
            split, rel = r["split"], r["rel"]
            modes = TRANSFORMS if split == "train" else ("original",)
            for mode in modes:
                # Mirrored variants are JPEG to keep the derived dataset compact.
                destrel = rel if mode == "original" else rel.with_name(rel.stem+"__mirror_"+mode+".jpg")
                ip = stage/split/"images"/destrel
                lp = stage/split/"labels"/destrel.with_suffix(".txt")
                ip.parent.mkdir(parents=True, exist_ok=True)
                lp.parent.mkdir(parents=True, exist_ok=True)
                if ip.exists() or lp.exists():
                    raise ValueError(f"Output name collision: {ip}")
                expected = transform(r["rows"],mode)
                if mode == "original":
                    shutil.copy2(r["ip"],ip)
                    shutil.copy2(r["lp"],lp)
                    if digest(ip) != r["sha"] or digest(lp) != digest(r["lp"]):
                        raise ValueError(f"Copy verification failed: {ip}")
                else:
                    with Image.open(r["ip"]) as im:
                        transformed = image_transform(im.convert("RGB"),mode)
                        transformed.save(ip, format="JPEG", quality=args.jpeg_quality,
                                         subsampling=0, optimize=True)
                        with Image.open(ip) as check:
                            if check.size != transformed.size:
                                raise ValueError(f"Mirror size mismatch: {ip}")
                            mad = sum(ImageStat.Stat(
                                ImageChops.difference(check.convert("RGB"), transformed)).mean)/3
                            if mad > 3.0:
                                raise ValueError(f"Mirror verification failed: {ip} mean|diff|={mad:.3f}")
                            max_mad = max(max_mad, mad)
                    lp.write_text("".join(str(c)+" "+" ".join(f"{z:.10f}" for z in (x,y,w,h))+"\n"
                                          for c,x,y,w,h in expected), encoding="utf-8")
                actual = labels(lp)
                if len(actual) != len(expected) or any(
                    a[0]!=b[0] or any(abs(x-y)>1e-8 for x,y in zip(a[1:],b[1:]))
                    for a,b in zip(actual,expected)):
                    raise ValueError(f"Label verification failed: {lp}")
                manifest.append(dict(split=split, source=rel.as_posix(),
                                     derived=destrel.as_posix(), transform=mode,
                                     source_sha256=r["sha"], instances=len(actual)))
        with (stage/"manifest.csv").open("w",encoding="utf-8",newline="") as f:
            writer = csv.DictWriter(f,fieldnames=list(manifest[0]))
            writer.writeheader()
            writer.writerows(manifest)
        for split in SPLITS:
            rs = [m for m in manifest if m["split"] == split]
            if len(rs) != report["splits"][split]["images"] or sum(m["instances"] for m in rs) != report["splits"][split]["instances"]:
                raise ValueError(f"Output count mismatch: {split}")
        # Relative paths keep the derived dataset usable after moving servers.
        (stage/"data.yaml").write_text(
            "train: train/images\nval: valid/images\ntest: test/images\n"
            "nc: 4\nnames: [broken, flash, good, string]\n", encoding="utf-8")
        report["mirror_check"] = {"jpeg_quality": args.jpeg_quality,
                                  "jpeg_subsampling": "4:4:4",
                                  "max_mean_abs_diff": round(max_mad,4)}
        (stage/"augmentation_report.json").write_text(json.dumps(report,indent=2,ensure_ascii=False),encoding="utf-8")
        stage.rename(output)
    print(f"Created {output}")


if __name__ == "__main__":
    main()
