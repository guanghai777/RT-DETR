#!/usr/bin/env python
"""Structural and 640 forward/backward preflight for the three Method-2 models.

This performs one synthetic optimization step per model, not an epoch or a
formal training run. LSBlock's SKA operator requires CUDA + Triton.
"""
import argparse
import gc
import importlib.metadata
import json
import platform
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch
import triton
import yaml

from ultralytics.nn.tasks import RTDETRDetectionModel

DATA_YAML = ROOT / "configs/datasets/EPRI_v11_mirror4_no_good.yaml"
MODEL_DIR = ROOT / "configs/experiments/method2-epri-no-good/models"
EXPERIMENTS = {
    "M2-S1": MODEL_DIR / "M2-S1-lsblock-lrsa.yaml",
    "M2-S2": MODEL_DIR / "M2-S2-lsblock-lrsa-dpb.yaml",
    "M2-S3": MODEL_DIR / "M2-S3-p2-p3-lsblock-lrsa-dpb.yaml",
}
EXPECTED = {
    "M2-S1": {"p2": "C2f", "p3": "C2f_LSBlock", "encoder": "TransformerEncoderLayer_LRSA"},
    "M2-S2": {"p2": "C2f", "p3": "C2f_LSBlock", "encoder": "TransformerEncoderLayer_LRSA_DPB"},
    "M2-S3": {"p2": "C2f_LSBlock", "p3": "C2f_LSBlock", "encoder": "TransformerEncoderLayer_LRSA_DPB"},
}
EXPECTED_IMAGES = {"train": 1200, "val": 100, "test": 88}
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def git_commit():
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True, stderr=subprocess.DEVNULL
        ).strip()
    except Exception:
        return None


def runtime_info():
    try:
        timm_version = importlib.metadata.version("timm")
    except importlib.metadata.PackageNotFoundError:
        timm_version = "not-installed"
    return {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "torch_cuda": torch.version.cuda,
        "triton": triton.__version__,
        "timm": timm_version,
        "cuda_available": torch.cuda.is_available(),
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "gpu_memory_gb": round(torch.cuda.get_device_properties(0).total_memory / 1e9, 2)
        if torch.cuda.is_available() else None,
    }


def resolve_dataset_path(value):
    path = Path(value).expanduser()
    return path.resolve() if path.is_absolute() else (DATA_YAML.parent / path).resolve()


def check_dataset():
    if not DATA_YAML.is_file():
        raise FileNotFoundError(f"Dataset YAML not found: {DATA_YAML}")
    data = yaml.safe_load(DATA_YAML.read_text(encoding="utf-8"))
    names = list(data.get("names", []))
    if int(data.get("nc", -1)) != 3 or names != ["broken", "flash", "string"]:
        raise RuntimeError(f"Unexpected dataset classes: nc={data.get('nc')} names={names}")
    paths = {}
    for split, expected_count in EXPECTED_IMAGES.items():
        image_dir = resolve_dataset_path(data[split])
        if not image_dir.is_dir():
            raise FileNotFoundError(f"{split} image directory not found: {image_dir}")
        image_files = [p for p in image_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES]
        count = len(image_files)
        if count != expected_count:
            raise RuntimeError(
                f"{split} image count mismatch: expected {expected_count}, found {count} in {image_dir}"
            )
        label_dir = image_dir.parent / "labels"
        if not label_dir.is_dir():
            raise FileNotFoundError(f"{split} label directory not found: {label_dir}")
        image_stems = {p.stem for p in image_files}
        label_stems = {p.stem for p in label_dir.glob("*.txt") if p.is_file()}
        orphan_labels = sorted(label_stems - image_stems)
        if orphan_labels:
            raise RuntimeError(f"{split} has label files without matching images: {orphan_labels[:10]}")
        paths[split] = {
            "images": str(image_dir), "labels": str(label_dir),
            "image_count": count, "label_count": len(label_stems),
            "images_without_label_file": len(image_stems - label_stems),
        }
    return {"nc": 3, "names": names, "splits": paths}


def assert_structure(exp_id, model):
    modules = model.model
    expected = EXPECTED[exp_id]
    observed = {
        "p2": type(modules[2]).__name__,
        "p3": type(modules[4]).__name__,
        "p4": type(modules[6]).__name__,
        "p5": type(modules[8]).__name__,
        "encoder": type(modules[10]).__name__,
        "neck_sni": [type(modules[i]).__name__ for i in (12, 17)],
        "neck_downsample": [type(modules[i]).__name__ for i in (21, 24)],
        "decoder": type(modules[-1]).__name__,
        "decoder_nc": getattr(modules[-1], "nc", None),
        "decoder_from": getattr(modules[-1], "f", None),
        "p5_repeats": len(getattr(modules[8], "m", [])),
    }
    if observed["p2"] != expected["p2"] or observed["p3"] != expected["p3"]:
        raise RuntimeError(f"{exp_id} backbone P2/P3 mismatch: {observed}")
    if observed["p4"] != "C2f_LGLB" or observed["p5"] != "C2f_LGLB" or observed["p5_repeats"] != 3:
        raise RuntimeError(f"{exp_id} P4/P5 LGLB layout mismatch: {observed}")
    if observed["encoder"] != expected["encoder"]:
        raise RuntimeError(f"{exp_id} encoder mismatch: {observed}")
    if observed["neck_sni"] != ["SNI", "SNI"] or observed["neck_downsample"] != ["GSConvE", "GSConvE"]:
        raise RuntimeError(f"{exp_id} RFPN mismatch: {observed}")
    if observed["decoder"] != "RTDETRDecoder" or observed["decoder_nc"] != 3:
        raise RuntimeError(f"{exp_id} decoder mismatch: {observed}")
    if observed["decoder_from"] != [20, 23, 26]:
        raise RuntimeError(f"{exp_id} Decoder must consume only P3/P4/P5: {observed['decoder_from']}")

    encoder = modules[10]
    if exp_id == "M2-S1":
        if type(encoder.attn).__name__ != "LRSA":
            raise RuntimeError(f"{exp_id} must use original LRSA, got {type(encoder.attn).__name__}")
    else:
        if type(encoder.attn).__name__ != "LRSA_DPB":
            raise RuntimeError(f"{exp_id} must use LRSA_DPB, got {type(encoder.attn).__name__}")
        bias = encoder.attn.build_position_bias(20, 20, device="cpu")
        if tuple(bias.shape) != (1, 8, 256, 237):
            raise RuntimeError(f"{exp_id} DPB bias shape mismatch: {tuple(bias.shape)}")
        rectangular_bias = encoder.attn.build_position_bias(16, 20, device="cpu")
        if tuple(rectangular_bias.shape) != (1, 8, 320, 302):
            raise RuntimeError(
                f"{exp_id} rectangular DPB bias shape mismatch: {tuple(rectangular_bias.shape)}"
            )
    return observed


def synthetic_batch(batch_size, device, nc=3, boxes_per_image=5):
    n = batch_size * boxes_per_image
    xywh = torch.cat(
        (
            torch.rand(n, 2, device=device) * 0.7 + 0.15,
            torch.rand(n, 2, device=device) * 0.25 + 0.05,
        ),
        dim=1,
    )
    return {
        "img": torch.rand(batch_size, 3, 640, 640, device=device),
        "cls": torch.randint(0, nc, (n,), device=device),
        "bboxes": xywh,
        "batch_idx": torch.arange(batch_size, device=device).repeat_interleave(boxes_per_image),
    }


def check_one(exp_id, model_path, batch_size, device, no_backward=False):
    model = None
    row = {"id": exp_id, "model": str(model_path.relative_to(ROOT)), "status": "loading"}
    try:
        model = RTDETRDetectionModel(str(model_path), nc=3, verbose=False)
        model.nc = 3
        row["structure"] = assert_structure(exp_id, model)
        row["params"] = sum(p.numel() for p in model.parameters())
        if no_backward:
            row["status"] = "loaded"
            return row

        model.to(device).train()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
        batch = synthetic_batch(batch_size, device)
        targets = {
            "cls": batch["cls"],
            "bboxes": batch["bboxes"],
            "batch_idx": batch["batch_idx"],
            "gt_groups": [(batch["batch_idx"] == i).sum().item() for i in range(batch_size)],
        }
        model.zero_grad(set_to_none=True)
        predictions = model.predict(batch["img"], batch=targets)
        loss, _ = model.loss(batch, predictions)
        if not torch.isfinite(loss).all():
            raise RuntimeError("non-finite loss")
        loss.backward()
        grads = [p.grad for p in model.parameters() if p.grad is not None]
        if not grads or not all(torch.isfinite(g).all() for g in grads):
            raise RuntimeError("missing or non-finite gradients")
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-4)
        optimizer.step()
        row.update(
            status="ok",
            loss=float(loss.detach().cpu()),
            peak_mem_gb=round(torch.cuda.max_memory_allocated(device) / 1e9, 3),
        )
        return row
    except torch.cuda.OutOfMemoryError:
        row["status"] = "oom"
        return row
    except Exception as exc:
        row["status"] = "error"
        row["error"] = f"{type(exc).__name__}: {exc}"
        return row
    finally:
        if model is not None:
            del model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def main():
    parser = argparse.ArgumentParser(description="M2 three-model structural/compute preflight")
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--device", default="0")
    parser.add_argument("--no-backward", action="store_true", help="Only build models and check structure")
    parser.add_argument("--json-out", default=None)
    args = parser.parse_args()

    if args.batch <= 0:
        raise SystemExit("--batch must be > 0")
    if not args.no_backward and not torch.cuda.is_available():
        raise SystemExit("M2 preflight requires CUDA: LSBlock's SKA operator is a Triton CUDA kernel.")
    if args.no_backward:
        device = torch.device("cpu")
    else:
        device = torch.device(f"cuda:{args.device}" if str(args.device).isdigit() else args.device)
        if device.type != "cuda":
            raise SystemExit("Use a CUDA device for LSBlock forward/backward.")
        torch.cuda.set_device(device)

    dataset = check_dataset()
    results = []
    for exp_id, model_path in EXPERIMENTS.items():
        if not model_path.is_file():
            raise FileNotFoundError(f"Model YAML not found: {model_path}")
        row = check_one(exp_id, model_path, args.batch, device, args.no_backward)
        results.append(row)
        print(
            f"[{exp_id}] status={row['status']} params={row.get('params')} "
            f"peak={row.get('peak_mem_gb')}GB loss={row.get('loss')}"
        )
        if row["status"] not in ({"loaded"} if args.no_backward else {"ok"}):
            break

    payload = {
        "runtime": runtime_info(),
        "git_commit": git_commit(),
        "dataset": dataset,
        "batch": args.batch,
        "device": str(device),
        "results": results,
    }
    if args.json_out:
        out = Path(args.json_out)
        if not out.is_absolute():
            out = ROOT / out
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"[json] {out}")
    allowed = {"loaded"} if args.no_backward else {"ok"}
    failed = [r for r in results if r["status"] not in allowed]
    if failed or len(results) != len(EXPERIMENTS):
        raise SystemExit(f"M2 preflight failed: {failed or 'not all groups were checked'}")
    print("[PASS] all three M2 models passed structural and compute preflight.")


if __name__ == "__main__":
    main()
