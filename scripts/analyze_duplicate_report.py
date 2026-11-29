#!/usr/bin/env python3
"""Summarize duplicate pairs and build review images.

Reads duplicates.csv + objects.csv produced by audit_dataset.py.
No dataset files are modified. Near-dhash rows are candidates, not confirmed
duplicates; exact/pixel rows are exact by hash.
"""
import argparse
import csv
from collections import Counter, defaultdict
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

EXACT = {"file_exact", "pixel_exact"}
FONT = ImageFont.load_default()


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        yield from csv.DictReader(f)


def write_csv(path, rows, fields):
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


class UF:
    def __init__(self):
        self.p = {}

    def add(self, x):
        self.p.setdefault(x, x)

    def find(self, x):
        self.add(x)
        while self.p[x] != x:
            self.p[x] = self.p[self.p[x]]
            x = self.p[x]
        return x

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.p[rb] = ra


def norm(p):
    return str(Path(p).resolve())


def load_objects(path):
    categories = defaultdict(set)
    meta = {}
    for r in read_csv(path):
        key = (r["dataset"], norm(r["image"]))
        categories[key].add(r["category"])
        meta[key] = (r["split"], r["image"])
    return categories, meta


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("duplicates", type=Path)
    p.add_argument("--objects", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--visual-pairs", type=int, default=24)
    args = p.parse_args()
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    cats, meta = load_objects(args.objects)

    kind = Counter()
    scope = Counter()
    split_matrix = Counter()
    cross_dataset = Counter()
    pairs = []
    ufs = {"exact": UF(), "near": UF()}
    for r in read_csv(args.duplicates):
        k = r["kind"]
        kind[k] += 1
        if r["cross_dataset"].lower() == "true":
            scope["cross_dataset"] += 1
        elif r["cross_split"].lower() == "true":
            scope["within_dataset_cross_split"] += 1
        else:
            scope["same_split"] += 1
        da, db = r["dataset_a"], r["dataset_b"]
        sa, sb = r["split_a"], r["split_b"]
        kk = "exact" if k in EXACT else "near"
        a = (da, norm(r["image_a"]))
        b = (db, norm(r["image_b"]))
        ufs[kk].union(a, b)
        pairs.append(dict(row=r, a=a, b=b, kk=kk,
                          distance=int(r["distance"])))
        if da == db:
            s1, s2 = sorted((sa, sb))
            split_matrix[(da, s1, s2, k)] += 1
        else:
            d1, d2 = sorted((da, db))
            cross_dataset[(d1, d2, k)] += 1

    write_csv(out / "duplicate-summary.csv",
              [{"scope": "kind", "key": k, "count": v} for k, v in sorted(kind.items())]
              + [{"scope": "scope", "key": k, "count": v} for k, v in sorted(scope.items())],
              ["scope", "key", "count"])
    write_csv(out / "duplicate-split-matrix.csv",
              [{"dataset": d, "split_a": a, "split_b": b, "kind": k, "count": v}
               for (d, a, b, k), v in sorted(split_matrix.items())],
              ["dataset", "split_a", "split_b", "kind", "count"])
    write_csv(out / "duplicate-cross-dataset.csv",
              [{"dataset_a": a, "dataset_b": b, "kind": k, "count": v}
               for (a, b, k), v in sorted(cross_dataset.items())],
              ["dataset_a", "dataset_b", "kind", "count"])

    cluster_rows = []
    class_impact = Counter()
    cluster_stats = {}
    for kk, uf in ufs.items():
        groups = defaultdict(list)
        for node in uf.p:
            groups[uf.find(node)].append(node)
        clusters = [g for g in groups.values() if len(g) >= 2]
        sizes = Counter(len(g) for g in clusters)
        max_size = max((len(g) for g in clusters), default=0)
        cross_ds = sum(len({n[0] for n in g}) > 1 for g in clusters)
        cross_sp = 0
        affected = set()
        for i, g in enumerate(sorted(clusters, key=len, reverse=True), 1):
            ds = sorted({n[0] for n in g})
            sp = sorted({meta[n][0] for n in g if n in meta})
            if len(sp) > 1:
                cross_sp += 1
            cc = Counter()
            for n in g:
                affected.add(n)
                for c in cats.get(n, ()):
                    cc[c] += 1
            for c in cc:
                class_impact[(kk, c)] += cc[c]
            cluster_rows.append(dict(cluster=f"{kk}_{i:04d}", kind=kk, size=len(g),
                                     datasets="|".join(ds), splits="|".join(sp),
                                     cross_dataset=len(ds) > 1, cross_split=len(sp) > 1,
                                     categories="|".join(c for c, _ in cc.most_common(12))))
        cluster_stats[kk] = dict(
            pair_rows=sum(1 for r in pairs if r["kk"] == kk),
            clusters=len(clusters),
            affected_images=len(affected),
            max_cluster=max_size,
            size_distribution=dict(sorted(sizes.items())),
            cross_dataset_clusters=cross_ds,
            cross_split_clusters=cross_sp,
        )
    write_csv(out / "duplicate-clusters.csv", cluster_rows,
              ["cluster", "kind", "size", "datasets", "splits",
               "cross_dataset", "cross_split", "categories"])
    write_csv(out / "duplicate-class-impact.csv",
              [{"kind": k, "category": c, "images_in_clusters": v}
               for (k, c), v in sorted(class_impact.items())],
              ["kind", "category", "images_in_clusters"])

    # Priority visual pairs: exact first, then cross-split train-test/train-val,
    # then cross-dataset, at low hamming distance.
    seen = set()
    priority = []
    for r in sorted(pairs, key=lambda z: (
            0 if z["row"]["kind"] in EXACT else 1,
            0 if z["row"]["cross_dataset"].lower() == "true" else 1,
            z["distance"])):
        key = tuple(sorted((r["a"], r["b"])))
        if key in seen:
            continue
        seen.add(key)
        ra = r["row"]
        if (ra["kind"] in EXACT or ra["cross_dataset"].lower() == "true"
                or (ra["cross_split"].lower() == "true"
                    and {ra["split_a"], ra["split_b"]} & {"train", "val", "test"})):
            priority.append(r)
        if len(priority) >= args.visual_pairs:
            break
    vrows = []
    vdir = out / "duplicate-pairs"
    vdir.mkdir()
    for i, r in enumerate(priority, 1):
        ra = r["row"]
        imgs = []
        for key in (r["a"], r["b"]):
            path = Path(key[1])
            try:
                im = Image.open(path).convert("RGB")
                im.thumbnail((520, 520))
            except Exception as e:
                im = Image.new("RGB", (520, 520), "white")
                ImageDraw.Draw(im).text((10, 10), f"open failed: {e}", fill="red")
            canvas = Image.new("RGB", (540, 570), "white")
            canvas.paste(im, ((540 - im.width) // 2, 30))
            d = ImageDraw.Draw(canvas)
            d.text((4, 4), f"{key[0]} | {Path(key[1]).name}", fill="black", font=FONT)
            imgs.append(canvas)
        sheet = Image.new("RGB", (1100, 610), "white")
        sheet.paste(imgs[0], (0, 0))
        sheet.paste(imgs[1], (560, 0))
        d = ImageDraw.Draw(sheet)
        d.text((4, 580), f"{ra['kind']} distance={ra['distance']} "
                          f"A={ra['split_a']} B={ra['split_b']}", fill="black", font=FONT)
        name = f"{i:03d}_{ra['kind']}_d{ra['distance']}.jpg"
        sheet.save(vdir / name, quality=92)
        vrows.append(dict(index=i, kind=ra["kind"], distance=ra["distance"],
                          dataset_a=ra["dataset_a"], split_a=ra["split_a"],
                          image_a=ra["image_a"], dataset_b=ra["dataset_b"],
                          split_b=ra["split_b"], image_b=ra["image_b"],
                          comparison=str(vdir / name)))
    write_csv(out / "duplicate-visual-pairs.csv", vrows,
              ["index", "kind", "distance", "dataset_a", "split_a", "image_a",
               "dataset_b", "split_b", "image_b", "comparison"])

    summary = dict(kind_counts=dict(kind), scope_counts=dict(scope),
                   split_matrix={f"{d}|{a}|{b}|{k}": v
                                 for (d, a, b, k), v in sorted(split_matrix.items())},
                   cross_dataset_counts={f"{a}|{b}|{k}": v
                                         for (a, b, k), v in sorted(cross_dataset.items())},
                   clusters=cluster_stats,
                   visual_pairs=len(vrows),
                   note="near_dhash clusters are review candidates, not confirmed duplicates")
    (out / "duplicate-analysis.json").write_text(
        __import__("json").dumps(summary, indent=2), encoding="utf-8")
    print(__import__("json").dumps(summary, indent=2))
    print("Wrote", out)


if __name__ == "__main__":
    main()
