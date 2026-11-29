#!/usr/bin/env python3
"""Read-only audit of YOLO detection datasets. Requires Pillow and PyYAML.

Example:
 python scripts/audit_dataset.py datasets/insulator-5cls-fixed/data.yaml configs/datasets/power-defects-9cls.yaml configs/datasets/EPRI_v11.yaml --output runs/dataset-audit
Reports use logical YAML split names, not physical directory names.
Near duplicates are candidates for manual review, not automatic deletions.
"""
import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import itertools
import json
import math
from pathlib import Path
import random

from PIL import Image, ImageDraw, ImageOps
import yaml

EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
RESAMPLE = getattr(Image, "Resampling", Image).LANCZOS


def csv_write(path, rows, fields):
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def quantiles(values):
    a = sorted(values)
    if not a:
        return {}
    return {str(q): a[round((len(a)-1)*q)] for q in (0, .1, .25, .5, .75, .9, 1)}


def dhash(im):
    p = list(im.convert("L").resize((9, 8), RESAMPLE).getdata())
    return sum((p[y*9+x] > p[y*9+x+1]) << (y*8+x)
               for y in range(8) for x in range(8))


def variants(im):
    for k in range(4):
        r = im.rotate(90*k, expand=True)
        yield dhash(r)
        yield dhash(ImageOps.mirror(r))


def label_path(path):
    parts = list(path.parts)
    i = max(i for i, x in enumerate(parts) if x == "images")
    parts[i] = "labels"
    return Path(*parts).with_suffix(".txt")


def inside(child, parent):
    _, x, y, w, h = child
    _, X, Y, W, H = parent
    iw = max(0, min(x+w/2, X+W/2)-max(x-w/2, X-W/2))
    ih = max(0, min(y+h/2, Y+H/2)-max(y-h/2, Y-H/2))
    return iw*ih/(w*h)


def audit(config, tag, out, args, entries, issues, object_rows):
    data = yaml.safe_load(config.read_text(encoding="utf-8"))
    raw = data["names"]
    names = {int(k): str(v) for k,v in raw.items()} if isinstance(raw,dict) else dict(enumerate(raw))
    if set(names) != set(range(len(names))) or int(data.get("nc",len(names))) != len(names):
        raise ValueError(f"{config}: invalid names/nc")
    base = Path(data.get("path", config.parent))
    if not base.is_absolute():
        base = config.parent / base
    base = base.resolve()
    root = out / tag
    root.mkdir()
    stats = {}
    samples = defaultdict(list)
    rng = random.Random(args.seed)
    for split in ("train","val","test"):
        if split not in data:
            raise ValueError(f"{config}: missing {split}")
        folders = data[split] if isinstance(data[split],list) else [data[split]]
        paths = []
        for folder in folders:
            d = (base / folder).absolute()
            if not d.is_dir():
                raise ValueError(f"Expected image directory: {d}")
            paths.extend(p for p in sorted(d.rglob("*")) if p.is_file() and p.suffix.lower() in EXT)
        if not paths:
            raise ValueError(f"{config}: empty {split}")
        counts, image_counts, combos, sizes = Counter(), Counter(), Counter(), Counter()
        parent_counts, contained = Counter(), Counter()
        areas, widths, heights, shortest, ratios, rel = (defaultdict(list) for _ in range(6))
        per_image = []
        for path in paths:
            label = label_path(path)
            ident = str(path)
            def issue(reason):
                issues.append(dict(dataset=tag,split=split,image=ident,reason=reason))
            try:
                with Image.open(path) as im:
                    im = im.convert("RGB")
                    W,H = im.size
                    small = im.copy()
                    small.thumbnail((256,256))
                    hashes = sorted(set(variants(small)))
                    pixel = hashlib.sha256(f"{W}x{H}:".encode()+im.tobytes()).hexdigest()
                filehash = hashlib.sha256(path.read_bytes()).hexdigest()
            except Exception as e:
                issue(f"image decode: {e}")
                continue
            entries.append(dict(dataset=tag,split=split,image=ident,sha256=filehash,pixels=pixel,hashes=hashes))
            boxes = []
            if not label.is_file():
                issue("missing label")
                continue
            try:
                lines = label.read_text(encoding="utf-8-sig").splitlines()
            except Exception as e:
                issue(f"label read: {e}")
                continue
            for i,line in enumerate(lines,1):
                if not line.strip():
                    continue
                try:
                    c,x,y,w,h = map(float,line.split())
                    if not all(math.isfinite(v) for v in (c,x,y,w,h)) or not c.is_integer() or int(c) not in names:
                        raise ValueError("invalid class or nonfinite value")
                    if not (w>0 and h>0 and x-w/2>=-1e-6 and y-h/2>=-1e-6 and x+w/2<=1+1e-6 and y+h/2<=1+1e-6):
                        raise ValueError("invalid bbox")
                    boxes.append((names[int(c)],x,y,w,h))
                except ValueError as e:
                    issue(f"label row {i}: {e}")
            if len(set(boxes)) != len(boxes):
                issue("duplicate identical label rows")
            per_image.append(len(boxes))
            present = set(b[0] for b in boxes)
            image_counts.update(present)
            combos[" + ".join(sorted(present)) or "(empty)"] += 1
            parents = [b for b in boxes if b[0] in ("insulator","string")]
            for c in present:
                samples[c].append((split,path,boxes))
            for b in boxes:
                c,x,y,w,h = b
                counts[c] += 1
                # RT-DETR stretch vs letterbox are separate configurable estimates.
                scale = args.imgsz/max(W,H)
                bw,bh = (w*args.imgsz,h*args.imgsz) if args.resize=="stretch" else (w*W*scale,h*H*scale)
                a = bw*bh
                group = "small" if a<32**2 else "medium" if a<96**2 else "large"
                sizes[c,group] += 1
                areas[c].append(w*h)
                widths[c].append(bw)
                heights[c].append(bh)
                shortest[c].append(min(bw,bh))
                ratios[c].append(max(w*W/(h*H),h*H/(w*W)))
                coverage = None
                if c not in ("insulator","string"):
                    parent_counts[c]+=1
                    matches = [(inside(b,p),p) for p in parents]
                    if matches:
                        coverage,p = max(matches,key=lambda z:(z[0],-z[1][3]*z[1][4]))
                        if coverage>=.95:
                            contained[c]+=1
                            rel[c].append(w*h/(p[3]*p[4]))
                object_rows.append(dict(dataset=tag,split=split,image=ident,category=c,
                    width=bw,height=bh,area=a,relative_area=w*h,size=group,
                    parent_coverage=coverage))
        stats[split] = dict(images=len(paths), labeled_images=len(per_image),
            instances=dict(counts), images_per_class=dict(image_counts), combinations=dict(combos),
            objects_per_image=quantiles(per_image), classes={
                c:dict(instances=counts[c],images=image_counts[c],
                    scale={s:sizes[c,s] for s in ("small","medium","large")},
                    relative_area=quantiles(areas[c]), width=quantiles(widths[c]),
                    height=quantiles(heights[c]), shortest_side=quantiles(shortest[c]),
                    original_aspect_ratio=quantiles(ratios[c]),
                    parent_candidates=parent_counts[c],contained_95=contained[c],
                    child_parent_area=quantiles(rel[c])) for c in names.values()})
    # Stratified samples per class and logical split. Draw all annotations.
    for c, rows in samples.items():
        for split in ("train","val","test"):
            pool = [r for r in rows if r[0]==split]
            n = len(pool) if c in args.full_class else min(args.samples,len(pool))
            folder = root/"samples"/c.replace("/","_")/split
            if n:
                folder.mkdir(parents=True,exist_ok=True)
            for i,(_,path,boxes) in enumerate(rng.sample(pool,n)):
                with Image.open(path) as im:
                    im=im.convert("RGB")
                    im.thumbnail((1280,1280))
                    draw=ImageDraw.Draw(im)
                    W,H=im.size
                    for name,x,y,w,h in boxes:
                        rect=((x-w/2)*W,(y-h/2)*H,(x+w/2)*W,(y+h/2)*H)
                        color="red" if name==c else "lime"
                        draw.rectangle(rect,outline=color,width=2)
                        draw.text((max(0,rect[0]),max(0,rect[1]-12)),name,fill=color,stroke_width=1,stroke_fill="black")
                    im.save(folder/f"{i:04d}_{path.stem[:100]}.jpg",quality=90)
    (root/"summary.json").write_text(json.dumps(dict(config=str(config),resize=args.resize,imgsz=args.imgsz,splits=stats),indent=2,ensure_ascii=False),encoding="utf-8")


def duplicates(entries, threshold):
    # Eight orientations per image; compare via band index. With t+1 disjoint
    # bands, any pair within t Hamming bits must share at least one band.
    # Exact file/pixel hashes are also checked independently.
    bands = threshold+1
    bounds = [(64*i//bands,64*(i+1)//bands) for i in range(bands)]
    index = defaultdict(set)
    exact = defaultdict(set)
    for i,e in enumerate(entries):
        candidates=set()
        for key in ("sha256","pixels"):
            candidates.update(exact[key,e[key]])
        keys=set()
        for h in e["hashes"]:
            for k,(a,b) in enumerate(bounds):
                keys.add((k,(h>>a)&((1<<(b-a))-1)))
        for key in keys:
            candidates.update(index[key])
        for j in sorted(candidates):
            other=entries[j]
            if e["sha256"]==other["sha256"]:
                kind,d="file_exact",0
            elif e["pixels"]==other["pixels"]:
                kind,d="pixel_exact",0
            else:
                d=min(bin(a^b).count("1") for a in e["hashes"] for b in other["hashes"])
                if d>threshold:
                    continue
                kind="near_dhash"
            yield dict(dataset_a=other["dataset"],split_a=other["split"],image_a=other["image"],
                       dataset_b=e["dataset"],split_b=e["split"],image_b=e["image"],
                       kind=kind,distance=d,cross_dataset=e["dataset"]!=other["dataset"],
                       cross_split=e["split"]!=other["split"])
        for key in keys:
            index[key].add(i)
        for key in ("sha256","pixels"):
            exact[key,e[key]].add(i)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("configs",nargs="+",type=Path)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--imgsz",type=int,default=640)
    p.add_argument("--resize",choices=("stretch","letterbox"),default="stretch")
    p.add_argument("--threshold",type=int,choices=range(0,9),default=4)
    p.add_argument("--samples",type=int,default=12)
    p.add_argument("--full-class",nargs="*",default=["Glass_Loss"])
    p.add_argument("--seed",type=int,default=42)
    args=p.parse_args()
    if args.imgsz<=0 or args.samples<0:
        p.error("imgsz must be positive and samples nonnegative")
    out=args.output.resolve()
    out.mkdir(parents=True,exist_ok=False)
    entries,issues,objects=[],[],[]
    for i,config in enumerate(args.configs):
        tag=f"{i+1:02d}_{config.resolve().parent.name if config.stem=='data' else config.stem}"
        print("Auditing",tag,flush=True)
        audit(config.resolve(),tag,out,args,entries,issues,objects)
    csv_write(out/"issues.csv",issues,["dataset","split","image","reason"])
    csv_write(out/"objects.csv",objects,["dataset","split","image","category","width","height","area","relative_area","size","parent_coverage"])
    fields=["dataset_a","split_a","image_a","dataset_b","split_b","image_b","kind","distance","cross_dataset","cross_split"]
    summary=Counter()
    print("Checking duplicate candidates...",flush=True)
    with (out/"duplicates.csv").open("w",encoding="utf-8-sig",newline="") as f:
        w=csv.DictWriter(f,fieldnames=fields)
        w.writeheader()
        for row in duplicates(entries,args.threshold):
            w.writerow(row)
            summary[row["kind"]]+=1
            if row["cross_dataset"]:
                summary["cross_dataset"]+=1
            elif row["cross_split"]:
                summary["within_dataset_cross_split"]+=1
    report=dict(images=len(entries),valid_objects=len(objects),issues=len(issues),
                duplicate_pairs=dict(summary),near_threshold=args.threshold,
                note="Near hashes are review candidates; crop, fog and similar-scene leakage may be missed. No source changes.")
    (out/"overview.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
    print(json.dumps(report,indent=2))
    print("Reports:",out)


if __name__=="__main__":
    main()
