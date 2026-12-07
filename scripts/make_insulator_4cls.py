#!/usr/bin/env python3
"""从 5 类绝缘子数据集派生 4 类数据集（默认去掉 Glass_Loss）。

规则：
  - 删除 --drop 指定类别的标注行（默认 Glass_Loss）；
  - 其余类别保持相对顺序，重新编号 0..n-1；
  - 过滤后没有剩余标注的图片整体丢弃（只含被删类别的图片），
    避免它们作为空标签背景图参与训练；
  - 保留原 split 目录结构（train/val/test）。

用法：
  python scripts/make_insulator_4cls.py
  python scripts/make_insulator_4cls.py --drop Glass_Dirty \
      --src datasets/insulator-5cls-fixed \
      --dst datasets/insulator-4cls-no-glassdirty --force
"""
import argparse
import shutil
import sys
from pathlib import Path

SRC_DEFAULT = Path("datasets/insulator-5cls-fixed")
DST_DEFAULT = Path("datasets/insulator-4cls-fixed")
DROP_DEFAULT = "Glass_Loss"
SPLITS = ("train", "val", "test")
IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def read_names(src: Path):
    yaml_path = src / "data.yaml"
    text = yaml_path.read_text(encoding="utf-8")
    # names 是 YAML 列表，这里用简单解析，避免额外依赖
    import re

    m = re.search(r"names\s*:\s*\[(.*?)\]", text, re.S)
    if not m:
        raise ValueError(f"无法从 {yaml_path} 解析 names")
    names = [x.strip().strip("'\"") for x in m.group(1).split(",") if x.strip()]
    if len(names) != 5:
        raise ValueError(f"预期 5 类源数据集，实际: {names}")
    return names


def convert_label(src_file: Path, dst_file: Path, drop_idx: int, remap: dict):
    kept = []
    for line in src_file.read_text(encoding="utf-8").splitlines():
        parts = line.split()
        if len(parts) != 5:
            continue
        cls = int(float(parts[0]))
        if cls == drop_idx:
            continue
        if cls not in remap:
            raise ValueError(f"未知类别 {cls}: {src_file}")
        kept.append(f"{remap[cls]} {' '.join(parts[1:])}")
    if not kept:
        return False
    dst_file.write_text("\n".join(kept) + "\n", encoding="utf-8")
    return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=str(SRC_DEFAULT))
    ap.add_argument("--dst", default=str(DST_DEFAULT))
    ap.add_argument("--drop", default=DROP_DEFAULT, help="要删除的类别名（默认 Glass_Loss）")
    ap.add_argument("--force", action="store_true", help="目标目录已存在时覆盖")
    args = ap.parse_args()

    src, dst = Path(args.src), Path(args.dst)
    if not src.is_dir():
        sys.exit(f"源目录不存在: {src}")
    if dst.exists():
        if not args.force:
            sys.exit(f"目标目录已存在: {dst}（加 --force 覆盖）")
        shutil.rmtree(dst)

    names = read_names(src)
    if args.drop not in names:
        sys.exit(f"源数据集不含类别 {args.drop}: {names}")
    drop_idx = names.index(args.drop)
    kept_names = [n for i, n in enumerate(names) if i != drop_idx]
    # 保持剩余类别的相对顺序，重新编号 0..n-1
    remap = {}
    next_idx = 0
    for i, name in enumerate(names):
        if i == drop_idx:
            continue
        remap[i] = next_idx
        next_idx += 1

    print(f"源: {src}  类别: {names}")
    print(f"丢弃: {args.drop} (id={drop_idx})")
    print(f"目标: {dst}  类别: {kept_names}")
    print(f"重映射: {remap}")

    for split in SPLITS:
        src_img_dir = src / "images" / split
        src_lbl_dir = src / "labels" / split
        dst_img_dir = dst / "images" / split
        dst_lbl_dir = dst / "labels" / split
        dst_img_dir.mkdir(parents=True, exist_ok=True)
        dst_lbl_dir.mkdir(parents=True, exist_ok=True)

        n_img = n_drop = n_obj = 0
        for img in sorted(src_img_dir.iterdir()):
            if img.suffix.lower() not in IMG_EXTS:
                continue
            lbl = src_lbl_dir / (img.stem + ".txt")
            if not lbl.is_file():
                raise FileNotFoundError(f"缺少标签: {lbl}")
            tmp_out = dst_lbl_dir / lbl.name
            if not convert_label(lbl, tmp_out, drop_idx, remap):
                # Glass_Loss-only 图片：丢弃
                if tmp_out.exists():
                    tmp_out.unlink()
                n_drop += 1
                continue
            shutil.copy2(img, dst_img_dir / img.name)
            n_img += 1
            n_obj += len(tmp_out.read_text(encoding="utf-8").splitlines())
        print(f"{split}: 保留 {n_img} 张，丢弃 {n_drop} 张，{n_obj} 个对象")

    (dst / "classes.txt").write_text("\n".join(kept_names) + "\n", encoding="utf-8")
    (dst / "data.yaml").write_text(
        "\n".join(
            [
                f"# 由 5 类数据集派生：去掉 {args.drop}，剩余类别重新编号",
                f'path: "{dst.resolve()}"',
                "train: images/train",
                "val: images/val",
                "test: images/test",
                f"nc: {len(kept_names)}",
                "names: [" + ", ".join(f"'{n}'" for n in kept_names) + "]",
                "",
            ]
        ),
        encoding="utf-8",
    )
    print(f"已生成 {dst}/classes.txt 和 {dst}/data.yaml")


if __name__ == "__main__":
    main()
