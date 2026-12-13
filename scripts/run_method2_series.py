#!/usr/bin/env python
"""Run the three M2 formal experiments serially, evaluating val/test after each.

No 150-epoch screening stage and no second training round. Each model is
trained once for 220 epochs. Any failed step stops the queue.
"""
import argparse
import hashlib
import json
import os
import shlex
import shutil
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import yaml

from experiment_names import make_evaluation_name, make_run_name

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs/experiments/method2-epri-no-good/experiments.yaml"
SERVER_ENV = ROOT / "configs/experiments/server.env"
DATA_YAML = ROOT / "configs/datasets/EPRI_v11_mirror4_no_good.yaml"
WEIGHTS_ROOT = ROOT / "weights/EPRI_v11_mirror4_no_good"


def read_server_env():
    values = {}
    if SERVER_ENV.is_file():
        for raw in SERVER_ENV.read_text(encoding="utf-8").splitlines():
            line = raw.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, value = line.split("=", 1)
            values[key.strip()] = value.strip().strip("'").strip('"')
    return values


def resolve_setting(cli_value, env_name, file_values, default):
    if cli_value is not None:
        return cli_value
    if os.environ.get(env_name):
        return os.environ[env_name]
    return file_values.get(env_name, default)


def validate_data_yaml():
    if not DATA_YAML.is_file():
        raise FileNotFoundError(f"Dataset YAML missing: {DATA_YAML}")
    data = yaml.safe_load(DATA_YAML.read_text(encoding="utf-8"))
    if int(data.get("nc", -1)) != 3 or list(data.get("names", [])) != ["broken", "flash", "string"]:
        raise RuntimeError("Dataset YAML must define nc=3 and names=[broken, flash, string].")
    for split in ("train", "val", "test"):
        p = Path(data[split]).expanduser()
        if not p.is_absolute():
            p = (DATA_YAML.parent / p).resolve()
        if not p.is_dir():
            raise FileNotFoundError(f"{split} image directory missing: {p}")


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def save_json(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def run_command(command, log_path=None):
    print("$ " + shlex.join([str(x) for x in command]), flush=True)
    log_file = None
    process = None
    try:
        if log_path is not None:
            log_path = Path(log_path)
            log_path.parent.mkdir(parents=True, exist_ok=True)
            log_file = log_path.open("w", encoding="utf-8")
            log_file.write("$ " + shlex.join([str(x) for x in command]) + "\n")
            log_file.flush()
        process = subprocess.Popen(
            [str(x) for x in command],
            cwd=ROOT,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
        for line in process.stdout:
            sys.stdout.write(line)
            sys.stdout.flush()
            if log_file:
                log_file.write(line)
                log_file.flush()
        code = process.wait()
        if code != 0:
            raise subprocess.CalledProcessError(code, command)
    except KeyboardInterrupt:
        if process is not None and process.poll() is None:
            process.terminate()
            process.wait()
        raise
    finally:
        if log_file:
            log_file.close()


def runtime_info():
    import platform
    import torch
    try:
        import triton
        triton_version = triton.__version__
    except Exception:
        triton_version = "not-importable"
    try:
        import timm
        timm_version = timm.__version__
    except Exception:
        timm_version = "not-importable"
    return {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "torch_cuda": torch.version.cuda,
        "triton": triton_version,
        "timm": timm_version,
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "gpu_memory_gb": round(torch.cuda.get_device_properties(0).total_memory / 1e9, 2)
        if torch.cuda.is_available() else None,
    }


def main():
    parser = argparse.ArgumentParser(description="Run M2-S1/S2/S3 once each, with immediate val/test.")
    parser.add_argument("--batch", type=int, default=None)
    parser.add_argument("--workers", type=int, default=None)
    parser.add_argument("--device", default=None)
    parser.add_argument("--dry-run", action="store_true", help="Build all models with train.py --formal --dry-run; do not train.")
    parser.add_argument("--skip-preflight", action="store_true",
                        help="Reuse a previously passed full preflight JSON; requires --preflight-json.")
    parser.add_argument("--preflight-json", default=None, help="JSON produced by check_method2_models.py.")
    args = parser.parse_args()

    file_values = read_server_env()
    batch = int(resolve_setting(args.batch, "BATCH", file_values, "16"))
    workers = int(resolve_setting(args.workers, "WORKERS", file_values, "4"))
    device = str(resolve_setting(args.device, "DEVICE", file_values, "0"))
    if batch <= 0 or workers < 0:
        raise SystemExit("batch must be >0 and workers must be >=0.")

    cfg = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    experiments = cfg["experiments"]
    validate_data_yaml()

    common_train_args = [
        "--formal",
        "--data", str(DATA_YAML.relative_to(ROOT)),
        "--epochs", "220",
        "--batch", str(batch),
        "--imgsz", "640",
        "--workers", str(workers),
        "--device", device,
        "--optimizer", "AdamW",
        "--lr0", "0.0001",
        "--weight-decay", "0.0001",
        "--lrf", "1.0",
        "--momentum", "0.9",
        "--warmup-epochs", "2000",
        "--warmup-momentum", "0.8",
        "--warmup-bias-lr", "0.1",
        "--no-cos-lr",
        "--close-mosaic", "0",
        "--save-period", "20",
        "--seed", "0",
        "--patience", "0",
        "--no-amp",
        "--deterministic",
        "--fraction", "1.0",
    ]

    if args.dry_run:
        for exp in experiments:
            command = [
                sys.executable, "-u", "train.py",
                *common_train_args,
                "--model", exp["model"],
                "--name", make_run_name(exp['id'], DATA_YAML.stem, batch, 'server', purpose='dry-run'),
                "--dry-run",
            ]
            run_command(command)
        print("[PASS] all three train.py formal dry-runs passed; no training was started.")
        return

    preflight_path = None
    if args.skip_preflight:
        if not args.preflight_json:
            raise SystemExit("--skip-preflight requires --preflight-json from a full check_method2_models.py run.")
        preflight_path = Path(args.preflight_json).expanduser()
        if not preflight_path.is_absolute():
            preflight_path = (ROOT / preflight_path).resolve()
        if not preflight_path.is_file():
            raise FileNotFoundError(f"Preflight JSON not found: {preflight_path}")
        preflight_data = json.loads(preflight_path.read_text(encoding="utf-8"))
        current_commit = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True, stderr=subprocess.DEVNULL
        ).strip()
        if preflight_data.get("git_commit") and preflight_data.get("git_commit") != current_commit:
            raise RuntimeError("Preflight report was generated from a different Git commit; rerun the preflight.")
        current_runtime = runtime_info()
        preflight_runtime = preflight_data.get("runtime", {})
        for key in ("python", "torch", "torch_cuda", "triton", "timm", "gpu", "gpu_memory_gb"):
            if preflight_runtime.get(key) != current_runtime.get(key):
                raise RuntimeError(
                    f"Preflight runtime mismatch for {key}: "
                    f"{preflight_runtime.get(key)!r} != {current_runtime.get(key)!r}"
                )
        expected_device = f"cuda:{device}" if device.isdigit() else device
        preflight_rows = preflight_data.get("results", [])
        if preflight_data.get("batch") != batch or preflight_data.get("device") != expected_device:
            raise RuntimeError(
                f"Preflight batch/device mismatch: expected {batch}/{expected_device}, "
                f"found {preflight_data.get('batch')}/{preflight_data.get('device')}"
            )
        if [row.get("id") for row in preflight_rows] != ["M2-S1", "M2-S2", "M2-S3"] or any(
            row.get("status") != "ok" for row in preflight_rows
        ):
            raise RuntimeError("Preflight JSON does not show all three M2 models passing full forward/backward.")

    run_tag = f"method2-epri-no-good-b{batch}-server"
    log_root = ROOT / "runs/logs" / run_tag
    output_names = {
        exp["id"]: make_run_name(exp['id'], DATA_YAML.stem, batch, 'server')
        for exp in experiments
    }
    planned_paths = []
    for exp in experiments:
        run_name = output_names[exp["id"]]
        planned_paths.extend([
            ROOT / "runs/train" / run_name,
            ROOT / "runs/val" / f"{run_name}-best-val",
            ROOT / "runs/val" / f"{run_name}-best-test",
            WEIGHTS_ROOT / run_name,
        ])
    collisions = [str(p) for p in planned_paths if p.exists()]
    if log_root.exists():
        collisions.append(str(log_root))
    if collisions:
        raise SystemExit("Refusing to overwrite existing paths:\n" + "\n".join(collisions))

    log_root.mkdir(parents=True, exist_ok=False)
    status_path = log_root / "status.json"
    status = {
        "run_tag": run_tag,
        "state": "preflight",
        "started_at": datetime.now().astimezone().isoformat(),
        "batch": batch,
        "workers": workers,
        "device": device,
        "dataset": str(DATA_YAML.relative_to(ROOT)),
        "runtime": runtime_info(),
        "experiments": [{"id": e["id"], "state": "pending"} for e in experiments],
    }
    save_json(status_path, status)

    try:
        if args.skip_preflight:
            shutil.copy2(preflight_path, log_root / "preflight.json")
            print(f"[preflight] Reused passed report: {preflight_path}", flush=True)
        else:
            preflight_command = [
                sys.executable, "-u", "scripts/check_method2_models.py",
                "--batch", str(batch),
                "--device", device,
                "--json-out", str((log_root / "preflight.json").relative_to(ROOT)),
            ]
            run_command(preflight_command, log_root / "preflight.log")
        status["state"] = "training"
        save_json(status_path, status)

        for index, exp in enumerate(experiments):
            exp_id = exp["id"]
            run_name = output_names[exp_id]
            item = status["experiments"][index]
            item["run_name"] = run_name
            item["state"] = "training"
            save_json(status_path, status)

            train_command = [
                sys.executable, "-u", "train.py",
                *common_train_args,
                "--model", exp["model"],
                "--name", run_name,
            ]
            train_log = log_root / f"{exp_id}-train.log"
            run_command(train_command, train_log)

            run_dir = ROOT / "runs/train" / run_name
            best = run_dir / "weights/best.pt"
            last = run_dir / "weights/last.pt"
            results_csv = run_dir / "results.csv"
            if not best.is_file() or not last.is_file() or not results_csv.is_file():
                raise FileNotFoundError(
                    f"{exp_id}: expected best.pt, last.pt and results.csv under {run_dir}"
                )

            milestone_epochs = list(range(20, 141, 20)) + list(range(145, 221, 5))
            milestone_sources = {
                epoch: run_dir / "weights" / f"epoch{epoch}.pt"
                for epoch in milestone_epochs
            }
            missing_milestones = [str(path) for path in milestone_sources.values() if not path.is_file()]
            if missing_milestones:
                raise FileNotFoundError(
                    f"{exp_id}: missing scheduled checkpoints: " + ", ".join(missing_milestones)
                )

            archive_dir = WEIGHTS_ROOT / run_name
            archive_dir.mkdir(parents=True, exist_ok=False)
            archived_best = archive_dir / "best.pt"
            archived_last = archive_dir / "last.pt"
            shutil.copy2(best, archived_best)
            shutil.copy2(last, archived_last)

            milestone_weights = {}
            for epoch, source in milestone_sources.items():
                target = archive_dir / f"epoch{epoch}.pt"
                shutil.copy2(source, target)
                milestone_weights[str(epoch)] = {
                    "path": str(target.relative_to(ROOT)),
                    "sha256": sha256_file(target),
                }

            import pandas as pd
            results_frame = pd.read_csv(results_csv)
            if len(results_frame) != 220:
                raise RuntimeError(
                    f"{exp_id}: expected 220 rows in results.csv, found {len(results_frame)}"
                )
            milestone_frame = results_frame.iloc[[epoch - 1 for epoch in milestone_epochs]].copy()
            milestone_frame.insert(0, "completed_epoch", milestone_epochs)
            milestone_csv = archive_dir / "milestones.csv"
            milestone_frame.to_csv(milestone_csv, index=False)
            archived_results = archive_dir / "results.csv"
            shutil.copy2(results_csv, archived_results)

            archive = {
                "id": exp_id,
                "run_name": run_name,
                "model_yaml": exp["model"],
                "data_yaml": str(DATA_YAML.relative_to(ROOT)),
                "run_dir": str(run_dir.relative_to(ROOT)),
                "batch": batch,
                "workers": workers,
                "device": device,
                "runtime": status["runtime"],
                "weights": {
                    "best": {"path": str(archived_best.relative_to(ROOT)), "sha256": sha256_file(archived_best)},
                    "last": {"path": str(archived_last.relative_to(ROOT)), "sha256": sha256_file(archived_last)},
                    "milestones": milestone_weights,
                },
                "metrics": {
                    "full_results_csv": str(archived_results.relative_to(ROOT)),
                    "milestones_csv": str(milestone_csv.relative_to(ROOT)),
                    "milestone_completed_epochs": milestone_epochs,
                },
                "checkpoint_schedule": {
                    "through_completed_epoch": 140,
                    "initial_interval_epochs": 20,
                    "after_140_interval_epochs": 5,
                    "completed_epochs": milestone_epochs,
                },
                "train_log": str(train_log.relative_to(ROOT)),
            }
            item["state"] = "evaluating_val"
            save_json(status_path, status)

            val_name = make_evaluation_name(run_name, 'best', 'val')
            val_log = log_root / f"{exp_id}-val.log"
            val_command = [
                sys.executable, "-u", "val.py",
                "--weights", str(best.relative_to(ROOT)),
                "--data", str(DATA_YAML.relative_to(ROOT)),
                "--split", "val",
                "--batch", str(batch),
                "--imgsz", "640",
                "--workers", str(workers),
                "--device", device,
                "--name", val_name,
            ]
            run_command(val_command, val_log)
            val_paper = ROOT / "runs/val" / val_name / "paper_data.txt"
            if not val_paper.is_file():
                raise FileNotFoundError(f"{exp_id}: val paper_data.txt not found: {val_paper}")

            item["state"] = "evaluating_test"
            save_json(status_path, status)
            test_name = make_evaluation_name(run_name, 'best', 'test')
            test_log = log_root / f"{exp_id}-test.log"
            test_command = [
                sys.executable, "-u", "val.py",
                "--weights", str(best.relative_to(ROOT)),
                "--data", str(DATA_YAML.relative_to(ROOT)),
                "--split", "test",
                "--batch", str(batch),
                "--imgsz", "640",
                "--workers", str(workers),
                "--device", device,
                "--name", test_name,
            ]
            run_command(test_command, test_log)
            test_paper = ROOT / "runs/val" / test_name / "paper_data.txt"
            if not test_paper.is_file():
                raise FileNotFoundError(f"{exp_id}: test paper_data.txt not found: {test_paper}")

            archive["evaluation"] = {
                "val_dir": str((ROOT / "runs/val" / val_name).relative_to(ROOT)),
                "val_paper_data": str(val_paper.relative_to(ROOT)),
                "test_dir": str((ROOT / "runs/val" / test_name).relative_to(ROOT)),
                "test_paper_data": str(test_paper.relative_to(ROOT)),
                "val_log": str(val_log.relative_to(ROOT)),
                "test_log": str(test_log.relative_to(ROOT)),
            }
            save_json(archive_dir / "archive.json", archive)
            item.update(
                state="completed",
                archive=str((archive_dir / "archive.json").relative_to(ROOT)),
                val_dir=str((ROOT / "runs/val" / val_name).relative_to(ROOT)),
                test_dir=str((ROOT / "runs/val" / test_name).relative_to(ROOT)),
            )
            save_json(status_path, status)
            print(f"[COMPLETE] {exp_id}: train + val + test + SHA256 archive passed.", flush=True)

        status["state"] = "completed"
        status["completed_at"] = datetime.now().astimezone().isoformat()
        save_json(status_path, status)
        print(f"[PASS] all three M2 experiments completed. Status: {status_path}", flush=True)
    except BaseException as exc:
        status["state"] = "failed"
        status["error"] = f"{type(exc).__name__}: {exc}"
        status["failed_at"] = datetime.now().astimezone().isoformat()
        save_json(status_path, status)
        raise


if __name__ == "__main__":
    main()
