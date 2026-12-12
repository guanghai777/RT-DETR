#!/usr/bin/env python
"""Build and execute 640px forward/backward smoke tests for the three Method-2 models.

Run on the intended training server from the repository root:
  python scripts/check_method2_models.py --batch 16 --device 0
Use --no-backward for a lightweight YAML/build/shape check only.
"""
import argparse
import gc
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch
import yaml
from ultralytics.nn.tasks import RTDETRDetectionModel

DATA_YAML = ROOT / "configs/datasets/EPRI_v11_mirror4_no_good.yaml"
MODELS = {
    "M2-S1": ROOT / "configs/experiments/method2-epri-no-good/models/M2-S1-lrsa.yaml",
    "M2-S2": ROOT / "configs/experiments/method2-epri-no-good/models/M2-S2-lrsa-dpb.yaml",
    "M2-S3": ROOT / "configs/experiments/method2-epri-no-good/models/M2-S3-p2-lsblock-lrsa-dpb.yaml",
}


def check_nc(path, expected=3):
    cfg = yaml.safe_load(path.read_text(encoding="utf-8"))
    nc = int(cfg.get("nc", len(cfg.get("names", []))))
    if nc != expected:
        raise RuntimeError(f"{path}: nc={nc}, expected={expected}")
    return cfg


def make_batch(batch_size, nc, device, boxes_per_image=5):
    n = batch_size * boxes_per_image
    boxes = torch.cat((
        torch.rand(n, 2, device=device) * 0.7 + 0.15,
        torch.rand(n, 2, device=device) * 0.25 + 0.05,
    ), dim=1)
    batch = {
        "img": torch.rand(batch_size, 3, 640, 640, device=device),
        "cls": torch.randint(0, nc, (n,), device=device),
        "bboxes": boxes,
        "batch_idx": torch.arange(batch_size, device=device).repeat_interleave(boxes_per_image),
    }
    return batch


def run_one(exp_id, model_yaml, batch_size, device, no_backward):
    cfg = check_nc(model_yaml)
    check_nc(DATA_YAML)
    model = RTDETRDetectionModel(str(model_yaml), nc=3, verbose=False)
    model.nc = 3
    decoder = model.model[-1]
    if getattr(decoder, "nc", None) != 3:
        raise RuntimeError(f"{exp_id}: decoder nc={getattr(decoder, 'nc', None)}")

    result = {
        "id": exp_id,
        "status": "built",
        "model_yaml": str(model_yaml.relative_to(ROOT)),
        "nc": 3,
        "decoder_nc": decoder.nc,
        "params": sum(p.numel() for p in model.parameters()),
        "batch": batch_size,
        "imgsz": 640,
    }
    if no_backward:
        del model
        gc.collect()
        return result

    try:
        model = model.to(device).train()
        if str(device).startswith("cuda"):
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(device)
        batch = make_batch(batch_size, 3, device)
        targets = {
            "cls": batch["cls"],
            "bboxes": batch["bboxes"],
            "batch_idx": batch["batch_idx"],
            "gt_groups": [(batch["batch_idx"] == i).sum().item() for i in range(batch_size)],
        }
        model.zero_grad(set_to_none=True)
        predictions = model.predict(batch["img"], batch=targets)
        loss, loss_items = model.loss(batch, predictions)
        if not torch.isfinite(loss).all():
            raise RuntimeError(f"{exp_id}: non-finite loss {loss.detach().cpu()}")
        loss.backward()
        grads = [p.grad for p in model.parameters() if p.grad is not None]
        if not grads or not all(torch.isfinite(g).all() for g in grads):
            raise RuntimeError(f"{exp_id}: missing or non-finite gradients")
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-4)
        optimizer.step()
        result.update(status="ok", loss=float(loss.detach().cpu()), backward="ok")
        if str(device).startswith("cuda"):
            result["peak_mem_gb"] = round(torch.cuda.max_memory_allocated(device) / 1e9, 3)
    finally:
        del model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--device", default="0")
    parser.add_argument("--no-backward", action="store_true")
    parser.add_argument("--json-out", default="runs/method2-preflight/results.json")
    args = parser.parse_args()

    if args.batch < 1:
        parser.error("--batch must be >= 1")
    device = f"cuda:{args.device}" if args.device.isdigit() else args.device
    if device.startswith("cuda") and not torch.cuda.is_available():
        raise SystemExit("CUDA requested but torch.cuda.is_available() is False")

    # Isolated attention-level check catches DPB coordinate/broadcast errors early.
    if not args.no_backward:
        from ultralytics.nn.extra_modules.method2_lrsa_dpb import LRSAWithDPB
        attention = LRSAWithDPB(256, num_heads=8).to(device).train()
        probe = torch.randn(2, 256, 20, 20, device=device, requires_grad=True)
        probe_out = attention(probe)
        if probe_out.shape != probe.shape or not torch.isfinite(probe_out).all():
            raise RuntimeError("LRSA-DPB attention shape/finite check failed")
        probe_out.mean().backward()
        if probe.grad is None or not torch.isfinite(probe.grad).all():
            raise RuntimeError("LRSA-DPB attention backward check failed")
        del attention, probe, probe_out
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    results = []
    for exp_id, path in MODELS.items():
        row = run_one(exp_id, path, args.batch, device, args.no_backward)
        results.append(row)
        print(json.dumps(row, ensure_ascii=False), flush=True)

    out = ROOT / args.json_out
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"device": device, "results": results}, indent=2, ensure_ascii=False),
                   encoding="utf-8")
    print(f"[saved] {out}")
    failures = [x for x in results if x["status"] != ("built" if args.no_backward else "ok")]
    if failures:
        raise SystemExit(f"{len(failures)} Method-2 preflight checks failed")


if __name__ == "__main__":
    main()
