#!/usr/bin/env python3
"""Parent-child box relationship audit for the three insulator datasets.

Reads YOLO labels only; does not modify any dataset. Containment is
intersection(child, parent) / area(child). R = area(child)/area(parent).
"""
import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
import yaml

PARENT = {"5cls": "insulator", "9cls": "insulator", "EPRI_v11": "string"}
NORMAL = {"EPRI_v11": {"good"}}
INDEPENDENT = {"9cls": {"damper", "damper_defect", "nest",
                        "junyahuan", "junyahuanqingxie"}}
EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}


def label_path(p):
    parts = list(p.parts)
    i = max(i for i, x in enumerate(parts) if x == "images")
    parts[i] = "labels"
    return Path(*parts).with_suffix(".txt")


def inter(a, b):
    x1, y1, x2, y2 = a
    X1, Y1, X2, Y2 = b
    iw = max(0, min(x2, X2) - max(x1, X1))
    ih = max(0, min(y2, Y2) - max(y1, Y1))
    return iw * ih


def q(a, p):
    return float(np.percentile(a, p)) if len(a) else float("nan")


def write_csv(path, rows, fields):
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("configs", nargs="+", type=Path)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)

    rows = []
    co_rows = []
    for cfg_path in args.configs:
        cfg_path = cfg_path.resolve()
        data = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
        names = data["names"]
        if isinstance(names, dict):
            names = {int(k): str(v) for k, v in names.items()}
        else:
            names = dict(enumerate(names))
        tag = cfg_path.stem if cfg_path.stem != "data" else cfg_path.parent.name
        if tag == "insulator-5cls-fixed":
            short = "5cls"
        elif tag == "power-defects-9cls":
            short = "9cls"
        elif tag == "EPRI_v11":
            short = "EPRI_v11"
        else:
            short = tag
        parent_name = PARENT.get(short)
        base = Path(data.get("path", cfg_path.parent))
        if not base.is_absolute():
            base = cfg_path.parent / base
        base = base.resolve()

        # split -> list of label boxes
        split_boxes = {}
        for split in ("train", "val", "test"):
            folders = data[split] if isinstance(data[split], list) else [data[split]]
            boxes = []
            for folder in folders:
                idir = (base / folder).absolute()
                for ip in sorted(idir.rglob("*")):
                    if not ip.is_file() or ip.suffix.lower() not in EXT:
                        continue
                    lp = label_path(ip)
                    objs = []
                    if lp.is_file():
                        for line in lp.read_text(encoding="utf-8-sig").splitlines():
                            f = line.split()
                            if len(f) != 5:
                                continue
                            try:
                                c = int(float(f[0]))
                                x, y, w, h = map(float, f[1:])
                            except Exception:
                                continue
                            if c in names and w > 0 and h > 0:
                                objs.append((names[c], (x-w/2, y-h/2, x+w/2, y+h/2),
                                             w*h))
                    boxes.append((str(ip), objs))
            split_boxes[split] = boxes

        def summarize(split, boxes):
            agg = defaultdict(lambda: dict(instances=0, candidates=0, contained=0, R=[]))
            parent_boxes = 0
            parents_with_child = 0
            per_parent_children = []
            images_parent_only = images_child_only = images_both = images_neither = 0
            for _, objs in boxes:
                parents = [b for n, b, a in objs if n == parent_name]
                children = [(n, b, a) for n, b, a in objs if n != parent_name]
                parent_boxes += len(parents)
                counts = [0] * len(parents)
                any_contained = False
                for n, b, a in children:
                    st = agg[n]
                    st["instances"] += 1
                    st["candidates"] += 1
                    best_i, best_c = None, 0.0
                    for i, pb in enumerate(parents):
                        pa = max(1e-12, (pb[2]-pb[0])*(pb[3]-pb[1]))
                        c = inter(b, pb) / max(1e-12, a)
                        if c > best_c:
                            best_c, best_i = c, i
                    if best_i is not None and best_c >= 0.95:
                        st["contained"] += 1
                        st["R"].append(a / max(1e-12, (parents[best_i][2]-parents[best_i][0]) *
                                               (parents[best_i][3]-parents[best_i][1])))
                        counts[best_i] += 1
                        any_contained = True
                per_parent_children.extend(counts)
                if any_contained: parents_with_child += sum(1 for v in counts if v)
                hp, hc = bool(parents), bool(children)
                if hp and hc and any_contained: images_both += 1
                elif hp and not hc: images_parent_only += 1
                elif hc and not hp: images_child_only += 1
                elif not hp and not hc: images_neither += 1
            for n, st in sorted(agg.items()):
                role = ("parent" if n == parent_name
                        else "independent" if n in INDEPENDENT.get(short, set())
                        else "normal" if n in NORMAL.get(short, set())
                        else "defect")
                rows.append(dict(
                    dataset=short, split=split, parent_class=parent_name,
                    child_class=n, child_role=role,
                    instances=st["instances"], parent_candidates=st["candidates"],
                    contained_95=st["contained"],
                    contained_pct=100*st["contained"]/max(1, st["candidates"]),
                    R_p10=q(st["R"], 10), R_p50=q(st["R"], 50), R_p90=q(st["R"], 90),
                    parent_boxes=parent_boxes, parents_with_child=parents_with_child,
                    children_per_parent_mean=float(np.mean(per_parent_children)) if per_parent_children else 0,
                    children_per_parent_median=float(np.median(per_parent_children)) if per_parent_children else 0,
                    children_per_parent_max=max(per_parent_children) if per_parent_children else 0,
                    images_with_both=images_both,
                ))
            co_rows.append(dict(dataset=short, split=split,
                                images_parent_only=images_parent_only,
                                images_child_only=images_child_only,
                                images_both=images_both,
                                images_neither=images_neither))

        for split in ("train", "val", "test"):
            summarize(split, split_boxes[split])
        all_boxes = split_boxes["train"] + split_boxes["val"] + split_boxes["test"]
        summarize("all", all_boxes)

    write_csv(out / "parent-child-summary.csv", rows,
              ["dataset", "split", "parent_class", "child_class", "child_role",
               "instances", "parent_candidates", "contained_95", "contained_pct",
               "R_p10", "R_p50", "R_p90", "parent_boxes", "parents_with_child",
               "children_per_parent_mean", "children_per_parent_median",
               "children_per_parent_max", "images_with_both"])
    write_csv(out / "parent-child-cooccurrence.csv", co_rows,
              ["dataset", "split", "images_parent_only", "images_child_only",
               "images_both", "images_neither"])
    print("Wrote", out)


if __name__ == "__main__":
    main()
