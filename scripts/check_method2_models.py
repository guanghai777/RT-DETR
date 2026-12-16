#!/usr/bin/env python
"""Structural and 640 forward/backward preflight for Method-2 experiment groups.

This performs one synthetic optimization step per model, not an epoch or a
formal training run. LSBlock's SKA operator requires CUDA + Triton.

The model/data/expected-split definitions come from the experiments manifest
given by --config; the default is the EPRI three-class Method-2 manifest.
"""
import argparse
import gc
import hashlib
import importlib.metadata
import json
import platform
import subprocess
import sys
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch
import triton
import yaml

from ultralytics.nn.tasks import RTDETRDetectionModel

DEFAULT_CONFIG = ROOT / "configs/experiments/method2-epri-no-good/experiments.yaml"
EXPECTED_STRUCTURE = {
    "M2-S1": {"p2": "C2f", "p3": "C2f_LSBlock", "encoder": "TransformerEncoderLayer_LRSA", "attention": "LRSA", "fusion": None},
    "M2-S2": {"p2": "C2f", "p3": "C2f_LSBlock", "encoder": "TransformerEncoderLayer_LRSA_DPB", "attention": "LRSA_DPB", "fusion": None},
    "M2-S3": {"p2": "C2f_LSBlock", "p3": "C2f_LSBlock", "encoder": "TransformerEncoderLayer_LRSA_DPB", "attention": "LRSA_DPB", "fusion": None},
    "M2-S4": {"p2": "C2f_LSBlock", "p3": "C2f", "encoder": "TransformerEncoderLayer_LRSA", "attention": "LRSA", "fusion": None},
    "M2-S5": {"p2": "C2f_LSBlock", "p3": "C2f", "encoder": "TransformerEncoderLayer_LRSA", "attention": "LRSA", "fusion": "P2P3DetailFusion"},
}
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


def resolve_root_path(value):
    path = Path(value).expanduser()
    return path.resolve() if path.is_absolute() else (ROOT / path).resolve()


def load_manifest(config_path):
    config = resolve_root_path(config_path)
    if not config.is_file():
        raise FileNotFoundError(f"Experiment manifest not found: {config}")
    cfg = yaml.safe_load(config.read_text(encoding="utf-8"))
    dataset = cfg["dataset"]
    splits = dataset.get("splits", {})
    expected_images = {}
    for split, manifest_key in (("train", "train"), ("val", "valid"), ("test", "test")):
        entry = splits.get(manifest_key)
        if not entry or "images" not in entry:
            raise RuntimeError(f"Manifest missing split image count for {manifest_key}: {config}")
        expected_images[split] = int(entry["images"])
    experiments = {}
    for item in cfg["experiments"]:
        experiments[item["id"]] = resolve_root_path(item["model"])
    allowed_orders = (["M2-S1", "M2-S2", "M2-S3"], ["M2-S4", "M2-S5"])
    if list(experiments) not in allowed_orders:
        raise RuntimeError(f"Manifest experiments must be one of {allowed_orders}, got {list(experiments)}")
    names = list(dataset.get("names", []))
    nc = int(dataset.get("nc", -1))
    if nc <= 0 or len(names) != nc:
        raise RuntimeError(f"Manifest nc/names invalid: nc={nc}, names={names}")
    return {
        "config": config,
        "dataset_id": dataset["id"],
        "data_yaml": resolve_root_path(dataset["yaml"]),
        "models": experiments,
        "expected_images": expected_images,
        "nc": nc,
        "names": names,
    }


def resolve_dataset_path(value, data_yaml):
    path = Path(value).expanduser()
    return path.resolve() if path.is_absolute() else (data_yaml.parent / path).resolve()


def check_dataset(manifest):
    data_yaml = manifest["data_yaml"]
    if not data_yaml.is_file():
        raise FileNotFoundError(f"Dataset YAML not found: {data_yaml}")
    data = yaml.safe_load(data_yaml.read_text(encoding="utf-8"))
    names = list(data.get("names", []))
    nc = manifest["nc"]
    if int(data.get("nc", -1)) != nc or names != manifest["names"]:
        raise RuntimeError(
            f"Unexpected dataset classes: nc={data.get('nc')} names={names}; "
            f"manifest expects nc={nc} names={manifest['names']}"
        )
    paths = {}
    for split, expected_count in manifest["expected_images"].items():
        image_dir = resolve_dataset_path(data[split], data_yaml)
        if not image_dir.is_dir():
            raise FileNotFoundError(f"{split} image directory not found: {image_dir}")
        image_files = [p for p in image_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES]
        count = len(image_files)
        if count != expected_count:
            raise RuntimeError(
                f"{split} image count mismatch: expected {expected_count}, found {count} in {image_dir}"
            )
        label_candidates = [image_dir.parent / "labels"]
        if image_dir.parent.name == "images":
            label_candidates.append(image_dir.parent.parent / "labels" / image_dir.name)
        label_dir = next((path for path in label_candidates if path.is_dir()), None)
        if label_dir is None:
            raise FileNotFoundError(
                f"{split} label directory not found; tried: {', '.join(map(str, label_candidates))}"
            )
        image_stems = {p.stem for p in image_files}
        label_stems = {p.stem for p in label_dir.glob("*.txt") if p.is_file()}
        orphan_labels = sorted(label_stems - image_stems)
        if orphan_labels:
            raise RuntimeError(f"{split} has label files without matching images: {orphan_labels[:10]}")
        for stem in sorted(label_stems):
            for lineno, raw in enumerate((label_dir / f"{stem}.txt").read_text(encoding="utf-8").splitlines(), 1):
                tokens = raw.split()
                if not tokens:
                    continue
                if len(tokens) != 5:
                    raise RuntimeError(f"Invalid label line {label_dir / f'{stem}.txt'}:{lineno}: {raw}")
                try:
                    class_id = int(float(tokens[0]))
                except ValueError as exc:
                    raise RuntimeError(f"Invalid class id in {stem}.txt:{lineno}: {raw}") from exc
                if not 0 <= class_id < nc:
                    raise RuntimeError(
                        f"Label class id out of range 0..{nc - 1} in {label_dir / f'{stem}.txt'}:{lineno}: {raw}"
                    )
        paths[split] = {
            "images": str(image_dir), "labels": str(label_dir),
            "image_count": count, "label_count": len(label_stems),
            "images_without_label_file": len(image_stems - label_stems),
        }
    return {
        "config": str(manifest["config"].relative_to(ROOT))
        if manifest["config"].is_relative_to(ROOT) else str(manifest["config"]),
        "id": manifest["dataset_id"],
        "nc": nc,
        "names": names,
        "splits": paths,
    }


def assert_structure(exp_id, model, nc):
    modules = model.model
    expected = EXPECTED_STRUCTURE[exp_id]
    is_s5 = exp_id == "M2-S5"
    encoder_idx = 11 if is_s5 else 10
    sni_idx = (13, 18) if is_s5 else (12, 17)
    down_idx = (22, 25) if is_s5 else (21, 24)
    decoder_from = [21, 24, 27] if is_s5 else [20, 23, 26]

    observed = {
        "p2": type(modules[2]).__name__, "p3": type(modules[4]).__name__,
        "p4": type(modules[6]).__name__, "p5": type(modules[8]).__name__,
        "encoder": type(modules[encoder_idx]).__name__,
        "neck_sni": [type(modules[i]).__name__ for i in sni_idx],
        "neck_downsample": [type(modules[i]).__name__ for i in down_idx],
        "decoder": type(modules[-1]).__name__,
        "decoder_nc": getattr(modules[-1], "nc", None),
        "decoder_from": getattr(modules[-1], "f", None),
        "p5_repeats": len(getattr(modules[8], "m", [])),
        "fusion": type(modules[9]).__name__ if is_s5 else None,
    }
    if (observed["p2"], observed["p3"]) != (expected["p2"], expected["p3"]):
        raise RuntimeError(f"{exp_id} P2/P3 mismatch: {observed}")
    if observed["p4"] != "C2f_LGLB" or observed["p5"] != "C2f_LGLB" or observed["p5_repeats"] != 3:
        raise RuntimeError(f"{exp_id} P4/P5 LGLB mismatch: {observed}")
    if observed["encoder"] != expected["encoder"] or observed["fusion"] != expected["fusion"]:
        raise RuntimeError(f"{exp_id} encoder/fusion mismatch: {observed}")
    if observed["neck_sni"] != ["SNI", "SNI"] or observed["neck_downsample"] != ["GSConvE", "GSConvE"]:
        raise RuntimeError(f"{exp_id} RFPN mismatch: {observed}")
    if observed["decoder"] != "RTDETRDecoder" or observed["decoder_nc"] != nc or observed["decoder_from"] != decoder_from:
        raise RuntimeError(f"{exp_id} decoder mismatch: {observed}")

    # Compare every RFPN layer and connection with the Method-1 full model.
    reference_path = ROOT / "configs/experiments/method1-epri-no-good/models/M1-111-full.yaml"
    reference = yaml.safe_load(reference_path.read_text())
    actual_layers = model.yaml["backbone"] + model.yaml["head"]
    reference_layers = reference["backbone"] + reference["head"]
    shift = int(is_s5)
    for base_idx in range(11, 28):
        expected_layer = list(reference_layers[base_idx])
        source = expected_layer[0]
        source = source if isinstance(source, list) else [source]
        mapped = [i + shift if i >= 9 else i for i in source]
        if is_s5 and base_idx == 18:
            mapped = [9]  # S5 sends fused P3 to the same RFPN input projection.
        expected_layer[0] = mapped if isinstance(expected_layer[0], list) else mapped[0]
        if actual_layers[base_idx + shift] != expected_layer:
            raise RuntimeError(f"{exp_id}: RFPN/decoder layer {base_idx + shift} differs from Method-1 RFPN")
    if modules[9 + shift].f != (8 if is_s5 else -1) or modules[encoder_idx].f != -1:
        raise RuntimeError(f"{exp_id}: P5 no longer feeds LRSA through input projection")
    if is_s5 and modules[9].f != [2, 4]:
        raise RuntimeError("M2-S5 must fuse P2(layer 2) and P3(layer 4)")
    observed["rfpn_matches_method1"] = True
    observed["p5_feeds_lrsa"] = True

    encoder = modules[encoder_idx]
    if type(encoder.attn).__name__ != expected["attention"]:
        raise RuntimeError(f"{exp_id} attention mismatch: {type(encoder.attn).__name__}")
    if expected["attention"] == "LRSA_DPB":
        bias = encoder.attn.build_position_bias(20, 20, device="cpu")
        if tuple(bias.shape) != (1, 8, 256, 237):
            raise RuntimeError(f"{exp_id} DPB bias shape mismatch: {tuple(bias.shape)}")
        rectangular_bias = encoder.attn.build_position_bias(16, 20, device="cpu")
        if tuple(rectangular_bias.shape) != (1, 8, 320, 302):
            raise RuntimeError(f"{exp_id} rectangular DPB bias mismatch: {tuple(rectangular_bias.shape)}")
    if is_s5:
        fusion = modules[9]
        if not hasattr(fusion, "p2_down") or not hasattr(fusion, "p2_proj"):
            raise RuntimeError("M2-S5 fusion module is missing P2 downsample/projection.")
        if tuple(fusion.fusion_weights.shape) != (2,):
            raise RuntimeError("M2-S5 fusion module must have two learnable fusion weights.")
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


def check_one(exp_id, model_path, batch_size, device, nc, no_backward=False):
    model = None
    row = {
        "id": exp_id,
        "model": str(model_path.relative_to(ROOT)) if model_path.is_relative_to(ROOT) else str(model_path),
        "status": "loading",
    }
    try:
        model = RTDETRDetectionModel(str(model_path), nc=nc, verbose=False)
        model.nc = nc
        row["structure"] = assert_structure(exp_id, model, nc)
        row["params"] = sum(p.numel() for p in model.parameters())
        if no_backward:
            row["status"] = "loaded"
            return row

        model.to(device).train()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
        batch = synthetic_batch(batch_size, device, nc=nc)
        targets = {
            "cls": batch["cls"],
            "bboxes": batch["bboxes"],
            "batch_idx": batch["batch_idx"],
            "gt_groups": [(batch["batch_idx"] == i).sum().item() for i in range(batch_size)],
        }
        model.zero_grad(set_to_none=True)
        feature_shapes = {}

        def capture_decoder(_module, inputs):
            feature_shapes["decoder"] = [list(x.shape) for x in inputs[0]]

        def capture_fusion(_module, inputs, output):
            feature_shapes["fusion_inputs"] = [list(x.shape) for x in inputs[0]]
            feature_shapes["fusion_output"] = list(output.shape)

        hooks = [model.model[-1].register_forward_pre_hook(capture_decoder)]
        if exp_id == "M2-S5":
            hooks.append(model.model[9].register_forward_hook(capture_fusion))
        try:
            predictions = model.predict(batch["img"], batch=targets)
        finally:
            for hook in hooks:
                hook.remove()
        expected_decoder = [[batch_size, 256, size, size] for size in (80, 40, 20)]
        if feature_shapes.get("decoder") != expected_decoder:
            raise RuntimeError(f"Decoder must receive only P3/P4/P5: {feature_shapes}")
        if exp_id == "M2-S5":
            if (feature_shapes.get("fusion_inputs") != [[batch_size, 128, 160, 160], [batch_size, 256, 80, 80]]
                    or feature_shapes.get("fusion_output") != [batch_size, 256, 80, 80]):
                raise RuntimeError(f"S5 P2/P3 fusion feature shapes mismatch: {feature_shapes}")
        row["feature_shapes"] = feature_shapes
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
        traceback.print_exc()
        return row
    finally:
        if model is not None:
            del model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def main():
    parser = argparse.ArgumentParser(description="M2 three-model structural/compute preflight")
    parser.add_argument("--config", default=str(DEFAULT_CONFIG),
                        help="experiments.yaml defining dataset and M2-S1/S2/S3 model paths")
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

    manifest = load_manifest(args.config)
    dataset = check_dataset(manifest)
    results = []
    for exp_id, model_path in manifest["models"].items():
        if not model_path.is_file():
            raise FileNotFoundError(f"Model YAML not found: {model_path}")
        model_cfg = yaml.safe_load(model_path.read_text(encoding="utf-8"))
        if int(model_cfg.get("nc", -1)) != manifest["nc"]:
            raise RuntimeError(
                f"{exp_id} model nc={model_cfg.get('nc')} does not match dataset nc={manifest['nc']}"
            )
        row = check_one(exp_id, model_path, args.batch, device, manifest["nc"], args.no_backward)
        results.append(row)
        print(
            f"[{exp_id}] status={row['status']} params={row.get('params')} "
            f"peak={row.get('peak_mem_gb')}GB loss={row.get('loss')}"
        )
        if row["status"] not in ({"loaded"} if args.no_backward else {"ok"}):
            break

    source_paths = [
        Path(__file__).resolve(), ROOT / "scripts/run_method2_local_series.py",
        ROOT / "train.py", ROOT / "val.py", ROOT / "ultralytics/engine/trainer.py",
        ROOT / "ultralytics/nn/tasks.py", ROOT / "ultralytics/nn/extra_modules/block.py",
        ROOT / "ultralytics/nn/extra_modules/transformer.py", manifest["config"],
        manifest["data_yaml"], *manifest["models"].values(),
        ROOT / "configs/experiments/method1-epri-no-good/models/M1-111-full.yaml",
    ]
    payload = {
        "source_sha256": {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
                          for p in source_paths},
        "runtime": runtime_info(),
        "git_commit": git_commit(),
        "config": dataset["config"],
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
    if failed or len(results) != len(manifest["models"]):
        raise SystemExit(f"M2 preflight failed: {failed or 'not all manifest groups were checked'}")
    print(f"[PASS] all {len(results)} manifest-listed M2 models passed structural and compute preflight.")


if __name__ == "__main__":
    main()
