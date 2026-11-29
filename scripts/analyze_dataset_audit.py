#!/usr/bin/env python3
"""Aggregate audit_dataset.py outputs into tables and figures.

Reads summary.json per dataset, objects.csv, and (optionally)
analysis/duplicate-analysis.json. Writes CSV tables and PNG/PDF figures.
No dataset files are modified.
"""
import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

TAGS = {
    "01_insulator-5cls-fixed": "5cls",
    "02_power-defects-9cls": "9cls",
    "03_EPRI_v11": "EPRI_v11",
}
PARENT = {"5cls": "insulator", "9cls": "insulator", "EPRI_v11": "string"}
FOCUS = {
    "5cls": ["broken_disc", "Glass_Loss", "Glass_Dirty", "pollution-flashover"],
    "9cls": ["insulator_stringdrop", "insulator_breakage", "insulator_flashover"],
    "EPRI_v11": ["broken", "flash"],
}


def q(a, p):
    return float(np.percentile(a, p)) if len(a) else float("nan")


def write_csv(path, rows, fields):
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        writerows = w.writerows
        writerows(rows)


def load_objects(path):
    rows = []
    with path.open(encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f):
            if r["dataset"] not in TAGS:
                continue
            r["ds"] = TAGS[r["dataset"]]
            for k in ("width", "height", "area", "relative_area"):
                r[k] = float(r[k])
            r["parent_coverage"] = (float(r["parent_coverage"])
                                    if r["parent_coverage"] not in ("", "None") else None)
            r["shortest"] = min(r["width"], r["height"])
            r["aspect"] = max(r["width"], r["height"]) / max(1e-9, min(r["width"], r["height"]))
            rows.append(r)
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--audit", type=Path, default=Path("runs/dataset-audit/all"))
    p.add_argument("--output", type=Path, default=Path("runs/dataset-audit/analysis"))
    p.add_argument("--figures", type=Path, default=Path("runs/dataset-audit/figures"))
    p.add_argument("--parent-child", type=Path,
                   default=Path("runs/dataset-audit/analysis/parent-child/parent-child-summary.csv"))
    args = p.parse_args()
    audit = args.audit.resolve()
    out = args.output.resolve()
    figs = args.figures.resolve()
    out.mkdir(parents=True, exist_ok=True)
    figs.mkdir(parents=True, exist_ok=True)

    summaries = {}
    for tag, short in TAGS.items():
        fp = audit / tag / "summary.json"
        summaries[short] = json.loads(fp.read_text(encoding="utf-8"))
    objects = load_objects(audit / "objects.csv")

    # Class distribution by logical split (from summary).
    rows = []
    for ds, s in summaries.items():
        for split, sv in s["splits"].items():
            for c, n in sv["instances"].items():
                rows.append(dict(dataset=ds, split=split, category=c,
                                 instances=n, images=sv["images_per_class"].get(c, 0)))
    write_csv(out / "class-distribution.csv", rows,
              ["dataset", "split", "category", "instances", "images"])

    # Overall and per-split scale summary.
    by = defaultdict(list)
    for r in objects:
        by[(r["ds"], "all", r["category"])].append(r)
        by[(r["ds"], r["split"], r["category"])].append(r)
    scale_rows, class_rows = [], []
    for ds, s in summaries.items():
        all_objs = [r for r in objects if r["ds"] == ds]
        for split in ["all", "train", "val", "test"]:
            objs = all_objs if split == "all" else [r for r in all_objs if r["split"] == split]
            if not objs:
                continue
            sizes = Counter(r["size"] for r in objs)
            shortest = np.array([r["shortest"] for r in objs])
            widths = np.array([r["width"] for r in objs])
            heights = np.array([r["height"] for r in objs])
            areas = np.array([r["area"] for r in objs])
            scale_rows.append(dict(
                dataset=ds, split=split, instances=len(objs),
                images=len({r["image"] for r in objs}),
                small=sizes["small"], medium=sizes["medium"], large=sizes["large"],
                small_pct=100*sizes["small"]/len(objs),
                medium_pct=100*sizes["medium"]/len(objs),
                large_pct=100*sizes["large"]/len(objs),
                width_median=q(widths, 50), height_median=q(heights, 50),
                shortest_median=q(shortest, 50), area_median=q(areas, 50),
            ))
            for c in sorted({r["category"] for r in objs}):
                co = [r for r in objs if r["category"] == c]
                cs = Counter(r["size"] for r in co)
                a = np.array([r["area"] for r in co])
                sh = np.array([r["shortest"] for r in co])
                wd = np.array([r["width"] for r in co])
                ht = np.array([r["height"] for r in co])
                ar = np.array([r["aspect"] for r in co])
                class_rows.append(dict(
                    dataset=ds, split=split, category=c, instances=len(co),
                    images=len({r["image"] for r in co}),
                    area_p10=q(a, 10), area_p50=q(a, 50), area_p90=q(a, 90),
                    width_p50=q(wd, 50), height_p50=q(ht, 50),
                    shortest_p10=q(sh, 10), shortest_p50=q(sh, 50),
                    shortest_p90=q(sh, 90), aspect_p10=q(ar, 10),
                    aspect_p50=q(ar, 50), aspect_p90=q(ar, 90),
                    small=cs["small"], medium=cs["medium"], large=cs["large"],
                    small_pct=100*cs["small"]/len(co),
                    medium_pct=100*cs["medium"]/len(co),
                    large_pct=100*cs["large"]/len(co),
                ))
    write_csv(out / "scale-summary.csv", scale_rows,
              ["dataset", "split", "instances", "images", "small", "medium", "large",
               "small_pct", "medium_pct", "large_pct", "width_median", "height_median",
               "shortest_median", "area_median"])
    write_csv(out / "class-scale-summary.csv", class_rows,
              ["dataset", "split", "category", "instances", "images",
               "area_p10", "area_p50", "area_p90", "width_p50", "height_p50",
               "shortest_p10", "shortest_p50", "shortest_p90",
               "aspect_p10", "aspect_p50", "aspect_p90",
               "small", "medium", "large", "small_pct", "medium_pct", "large_pct"])

    # Geometric projection onto P2-P5 feature maps (stride 4/8/16/32).
    feat_rows = []
    for ds in TAGS.values():
        for c in sorted({r["category"] for r in objects if r["ds"] == ds}):
            co = [r for r in objects if r["ds"] == ds and r["category"] == c]
            if not co:
                continue
            sh = np.array([r["shortest"] for r in co])
            for layer, stride in (("P2", 4), ("P3", 8), ("P4", 16), ("P5", 32)):
                cells = sh / stride
                feat_rows.append(dict(dataset=ds, category=c, layer=layer, stride=stride,
                                      instances=len(cells),
                                      lt1_pct=100*np.mean(cells < 1),
                                      lt2_pct=100*np.mean(cells < 2),
                                      lt4_pct=100*np.mean(cells < 4)))
    write_csv(out / "feature-projection.csv", feat_rows,
              ["dataset", "category", "layer", "stride", "instances",
               "lt1_pct", "lt2_pct", "lt4_pct"])

    # Co-occurrence matrix from summary combinations.
    co_rows = []
    for ds, s in summaries.items():
        combo = Counter()
        for sv in s["splits"].values():
            for k, v in sv["combinations"].items():
                combo[k] += v
        co_rows.append(dict(dataset=ds, combinations=json.dumps(combo, ensure_ascii=False)))
    write_csv(out / "cooccurrence-summary.csv", co_rows, ["dataset", "combinations"])

    # ---------- figures ----------
    colors = plt.get_cmap("tab20")
    # fig1: class instances per dataset
    fig, axes = plt.subplots(1, 3, figsize=(16, 5.5))
    for ax, ds in zip(axes, TAGS.values()):
        cc = Counter(r["category"] for r in objects if r["ds"] == ds)
        ks = sorted(cc)
        ax.barh(range(len(ks)), [cc[k] for k in ks], color=[colors(i % 20) for i in range(len(ks))])
        ax.set_yticks(range(len(ks))); ax.set_yticklabels(ks, fontsize=8)
        ax.set_title(f"{ds}: {sum(cc.values())} instances")
        ax.set_xlabel("instances")
        ax.invert_yaxis()
    fig.tight_layout(); fig.savefig(figs / "fig1_class_instances.png", dpi=180)
    fig.savefig(figs / "fig1_class_instances.pdf"); plt.close(fig)

    # fig2: split-wise class distribution
    fig, axes = plt.subplots(1, 3, figsize=(18, 5.5))
    for ax, ds in zip(axes, TAGS.values()):
        classes = sorted({r["category"] for r in objects if r["ds"] == ds})
        x = np.arange(len(classes)); width = 0.26
        for i, split in enumerate(["train", "val", "test"]):
            vals = [sum(1 for r in objects if r["ds"] == ds and r["split"] == split
                        and r["category"] == c) for c in classes]
            ax.bar(x + (i-1)*width, vals, width, label=split)
        ax.set_xticks(x); ax.set_xticklabels(classes, rotation=55, ha="right", fontsize=7)
        ax.set_title(ds); ax.set_ylabel("instances"); ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(figs / "fig2_split_class_distribution.png", dpi=180)
    fig.savefig(figs / "fig2_split_class_distribution.pdf"); plt.close(fig)

    # fig3: normalized area histograms for focus classes
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))
    for ax, ds in zip(axes, TAGS.values()):
        for c in FOCUS[ds]:
            vals = [r["relative_area"] for r in objects if r["ds"] == ds and r["category"] == c]
            if vals:
                ax.hist(vals, bins=30, alpha=.55, label=c, log=True)
        ax.set_title(ds); ax.set_xlabel("normalized box area"); ax.set_ylabel("count (log)")
        ax.legend(fontsize=7)
    fig.tight_layout(); fig.savefig(figs / "fig3_relative_area.png", dpi=180)
    fig.savefig(figs / "fig3_relative_area.pdf"); plt.close(fig)

    # fig4: small/medium/large
    fig, ax = plt.subplots(figsize=(9, 4.5))
    dss = list(TAGS.values())
    small = [100*sum(r["size"] == "small" for r in objects if r["ds"] == ds)/max(1, sum(r["ds"] == ds for r in objects)) for ds in dss]
    med = [100*sum(r["size"] == "medium" for r in objects if r["ds"] == ds)/max(1, sum(r["ds"] == ds for r in objects)) for ds in dss]
    large = [100*sum(r["size"] == "large" for r in objects if r["ds"] == ds)/max(1, sum(r["ds"] == ds for r in objects)) for ds in dss]
    ax.bar(dss, small, label="small")
    ax.bar(dss, med, bottom=small, label="medium")
    ax.bar(dss, large, bottom=np.array(small)+np.array(med), label="large")
    ax.set_ylabel("% instances"); ax.set_title("S/M/L at 640 (stretch)"); ax.legend()
    fig.tight_layout(); fig.savefig(figs / "fig4_sml.png", dpi=180)
    fig.savefig(figs / "fig4_sml.pdf"); plt.close(fig)

    # fig5/6: shortest side and aspect ratio boxplots for focus classes
    for fname, key, ylabel in (("fig5_shortest_side", "shortest", "shortest side (px @640)"),
                               ("fig6_aspect_ratio", "aspect", "aspect ratio")):
        fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))
        for ax, ds in zip(axes, TAGS.values()):
            data, labels = [], []
            for c in FOCUS[ds]:
                vals = [r[key] for r in objects if r["ds"] == ds and r["category"] == c]
                if vals:
                    data.append(vals); labels.append(c)
            if data:
                ax.boxplot(data, tick_labels=labels, showfliers=False)
            ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=7)
            ax.set_title(ds); ax.set_ylabel(ylabel)
        fig.tight_layout(); fig.savefig(figs / f"{fname}.png", dpi=180)
        fig.savefig(figs / f"{fname}.pdf"); plt.close(fig)

    # fig8: co-occurrence heatmaps from full label combinations
    fig, axes = plt.subplots(1, 3, figsize=(17, 5))
    for ax, ds in zip(axes, TAGS.values()):
        classes = sorted({r["category"] for r in objects if r["ds"] == ds})
        idx = {c: i for i, c in enumerate(classes)}
        mat = np.zeros((len(classes), len(classes)), dtype=int)
        for sv in summaries[ds]["splits"].values():
            for k, n in sv["combinations"].items():
                parts = [] if k == "(empty)" else [p.strip() for p in k.split("+")]
                for a in parts:
                    for b in parts:
                        if a in idx and b in idx:
                            mat[idx[a], idx[b]] += n
        im = ax.imshow(mat, cmap="Blues")
        ax.set_xticks(range(len(classes))); ax.set_xticklabels(classes, rotation=60, ha="right", fontsize=6)
        ax.set_yticks(range(len(classes))); ax.set_yticklabels(classes, fontsize=6)
        ax.set_title(ds)
    fig.tight_layout(); fig.savefig(figs / "fig8_cooccurrence.png", dpi=180)
    fig.savefig(figs / "fig8_cooccurrence.pdf"); plt.close(fig)

    # fig7: parent-child containment and relative area
    if args.parent_child.is_file():
        pc = list(csv.DictReader(args.parent_child.open(encoding="utf-8-sig")))
        pc = [r for r in pc if r["split"] == "all"]
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        labels, vals = [], []
        for r in pc:
            labels.append(f"{r['dataset']}:{r['child_class']}")
            vals.append(float(r["contained_pct"]))
        axes[0].barh(range(len(labels)), vals)
        axes[0].set_yticks(range(len(labels))); axes[0].set_yticklabels(labels, fontsize=6)
        axes[0].invert_yaxis(); axes[0].set_xlabel("% boxes contained in parent")
        axes[0].set_title("parent coverage (containment >= 0.95)")
        labels2, p10, p50, p90 = [], [], [], []
        for r in pc:
            if r["R_p50"] in ("", "nan"):
                continue
            labels2.append(f"{r['dataset']}:{r['child_class']}")
            p10.append(float(r["R_p10"])); p50.append(float(r["R_p50"])); p90.append(float(r["R_p90"]))
        x = np.arange(len(labels2))
        axes[1].errorbar(x, p50, yerr=[np.array(p50)-np.array(p10), np.array(p90)-np.array(p50)],
                         fmt="o", capsize=3)
        axes[1].set_xticks(x); axes[1].set_xticklabels(labels2, rotation=55, ha="right", fontsize=6)
        axes[1].set_ylabel("child area / parent area")
        axes[1].set_title("relative defect area R (p10-p90)")
        fig.tight_layout(); fig.savefig(figs / "fig7_parent_child.png", dpi=180)
        fig.savefig(figs / "fig7_parent_child.pdf"); plt.close(fig)

    # fig9: duplicate scopes if analysis exists
    dup = audit / "analysis" / "duplicate-analysis.json"
    if dup.is_file():
        d = json.loads(dup.read_text(encoding="utf-8"))
        keys = ["file_exact", "pixel_exact", "near_dhash"]
        vals = [d["kind_counts"].get(k, 0) for k in keys]
        fig, ax = plt.subplots(figsize=(7, 4))
        ax.bar(keys, vals)
        ax.set_ylabel("pairs"); ax.set_title("duplicate candidate pairs")
        fig.tight_layout(); fig.savefig(figs / "fig9_duplicates.png", dpi=180)
        fig.savefig(figs / "fig9_duplicates.pdf"); plt.close(fig)

    print("Wrote", out, "and", figs)


if __name__ == "__main__":
    main()
