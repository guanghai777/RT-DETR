#!/usr/bin/env python
"""Run manifest-listed M2 formal experiments locally, evaluating val/test after each.

Each model is trained once for the epochs specified in its experiment manifest.
After every training the script verifies the scheduled checkpoints, archives
best/last/epoch checkpoints with SHA256, and evaluates best.pt on val and test.
Any failure stops the queue and preserves the partial artifacts.
"""
import argparse
import csv
import fcntl
import hashlib
import json
import os
import shlex
import shutil
import signal
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import yaml

from experiment_names import make_evaluation_name, make_run_name

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = ROOT / "configs/experiments/method2-insulator-4cls-no-glassdirty/experiments.yaml"
ALLOWED_EXPERIMENT_ORDERS = (
    ("M2-S1", "M2-S2", "M2-S3"),
    ("M2-S4", "M2-S5"),
)


def milestone_epochs(epochs):
    """Match trainer.save_model(), using completed (one-based) epochs."""
    return list(range(20, min(epochs, 140) + 1, 20)) + list(range(145, epochs + 1, 5))


CURRENT_CHILD = None


def now():
    return datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(timespec="seconds")


def timestamp():
    return datetime.now(ZoneInfo("Asia/Shanghai")).strftime("%Y%m%d-%H%M%S")


def resolve_root_path(value):
    path = Path(value).expanduser()
    return path.resolve() if path.is_absolute() else (ROOT / path).resolve()


def relative_to_root(path):
    path = Path(path).resolve()
    return str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path)


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def save_json(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def runtime_info():
    """Collect runtime metadata in a short-lived child so the queue holds no CUDA context."""
    code = r"""
import importlib.metadata, json, platform, torch
try:
    import triton
    triton_version = triton.__version__
except Exception:
    triton_version = "not-importable"
try:
    timm_version = importlib.metadata.version("timm")
except importlib.metadata.PackageNotFoundError:
    timm_version = "not-installed"
print(json.dumps({
    "python": platform.python_version(),
    "torch": torch.__version__,
    "torch_cuda": torch.version.cuda,
    "triton": triton_version,
    "timm": timm_version,
    "cuda_available": torch.cuda.is_available(),
    "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
    "gpu_memory_gb": round(torch.cuda.get_device_properties(0).total_memory / 1e9, 2)
    if torch.cuda.is_available() else None,
}))
"""
    output = subprocess.check_output([sys.executable, "-c", code], cwd=ROOT, text=True)
    return json.loads(output.strip().splitlines()[-1])


def load_manifest(config_path):
    config = resolve_root_path(config_path)
    if not config.is_file():
        raise FileNotFoundError(f"Experiment manifest not found: {config}")
    cfg = yaml.safe_load(config.read_text(encoding="utf-8"))
    dataset = cfg["dataset"]
    training = cfg["training"]
    experiments = cfg["experiments"]
    names = list(dataset.get("names", []))
    nc = int(dataset.get("nc", -1))
    if nc <= 0 or len(names) != nc:
        raise RuntimeError(f"Manifest nc/names invalid: nc={nc}, names={names}")
    ids = [item["id"] for item in experiments]
    if tuple(ids) not in ALLOWED_EXPERIMENT_ORDERS:
        raise RuntimeError(f"Manifest experiment order must be one of {ALLOWED_EXPERIMENT_ORDERS}, got {ids}")
    expected_training = {
        "formal": True,
        "imgsz": 640,
        "optimizer": "AdamW",
        "lr0": 0.0001,
        "weight_decay": 0.0001,
        "lrf": 1.0,
        "momentum": 0.9,
        "warmup_iterations": 2000,
        "warmup_momentum": 0.8,
        "warmup_bias_lr": 0.1,
        "cos_lr": False,
        "seed": 0,
        "patience": 0,
        "amp": False,
        "deterministic": True,
        "fraction": 1.0,
        "close_mosaic": 0,
        "save_period": 20,
        "formal_runs_per_group": 1,
        "staged_150_to_220": False,
    }
    for key, expected in expected_training.items():
        actual = training.get(key)
        if isinstance(expected, float) and isinstance(actual, (int, float)):
            if abs(float(actual) - expected) > 1e-12:
                raise RuntimeError(f"Manifest training.{key}={actual!r}, expected {expected!r}")
        elif actual != expected:
            raise RuntimeError(f"Manifest training.{key}={actual!r}, expected {expected!r}")
    epochs = training.get("epochs")
    if type(epochs) is not int or epochs <= 0:
        raise RuntimeError(f"Manifest training.epochs must be a positive integer, got {epochs!r}")
    if tuple(ids) == ALLOWED_EXPERIMENT_ORDERS[0] and epochs != 220:
        raise RuntimeError("The existing S1/S2/S3 plan remains frozen at 220 epochs.")
    splits = dataset.get("splits", {})
    expected_images = {}
    for split, manifest_key in (("train", "train"), ("val", "valid"), ("test", "test")):
        entry = splits.get(manifest_key)
        if not entry or "images" not in entry:
            raise RuntimeError(f"Manifest missing split image count for {manifest_key}")
        expected_images[split] = int(entry["images"])
    models = {}
    for item in experiments:
        model_path = resolve_root_path(item["model"])
        if not model_path.is_file():
            raise FileNotFoundError(f"Model YAML not found: {model_path}")
        model_cfg = yaml.safe_load(model_path.read_text(encoding="utf-8"))
        if int(model_cfg.get("nc", -1)) != nc:
            raise RuntimeError(f"{item['id']} model nc={model_cfg.get('nc')} != dataset nc={nc}")
        reference = ROOT / "configs/experiments/method2-epri-no-good/models" / model_path.name
        if reference.is_file():
            reference_cfg = yaml.safe_load(reference.read_text(encoding="utf-8"))
            reference_cfg["nc"] = model_cfg["nc"]
            if reference_cfg != model_cfg:
                raise RuntimeError(f"{item['id']}: model structure differs from {relative_to_root(reference)}")
        models[item["id"]] = model_path
    data_yaml = resolve_root_path(dataset["yaml"])
    if not data_yaml.is_file():
        raise FileNotFoundError(f"Dataset YAML not found: {data_yaml}")
    data_cfg = yaml.safe_load(data_yaml.read_text(encoding="utf-8"))
    data_names = list(data_cfg.get("names", []))
    if int(data_cfg.get("nc", -1)) != nc or data_names != names:
        raise RuntimeError(
            f"Dataset YAML classes mismatch: nc={data_cfg.get('nc')} names={data_names}; "
            f"manifest expects nc={nc} names={names}"
        )
    for split, expected in expected_images.items():
        value = Path(data_cfg[split])
        image_dir = value.resolve() if value.is_absolute() else (data_yaml.parent / value).resolve()
        if not image_dir.is_dir():
            raise FileNotFoundError(f"{split} image directory missing: {image_dir}")
        count = sum(1 for p in image_dir.iterdir() if p.is_file() and p.suffix.lower() in
                    {".jpg", ".jpeg", ".png", ".bmp", ".webp"})
        if count != expected:
            raise RuntimeError(f"{split} image count {count} != manifest {expected}")
    return {
        "config_path": config,
        "config": cfg,
        "dataset_id": dataset["id"],
        "data_yaml": data_yaml,
        "nc": nc,
        "names": names,
        "training": training,
        "evaluation": cfg.get("evaluation", {}),
        "models": models,
        "experiment_order": ids,
    }


def validate_preflight(data, manifest, batch, device):
    if data.get("git_commit"):
        current_commit = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True, stderr=subprocess.DEVNULL
        ).strip()
        if data["git_commit"] != current_commit:
            raise RuntimeError("Preflight report was generated from a different Git commit; rerun the preflight.")
    fingerprint = data.get("source_sha256", {})
    if manifest["experiment_order"] == ["M2-S4", "M2-S5"] and not fingerprint:
        raise RuntimeError("S4/S5 preflight report must include source SHA256 fingerprints.")
    for path, digest in fingerprint.items():
        if sha256_file(resolve_root_path(path)) != digest:
            raise RuntimeError(f"Source changed after preflight: {path}; rerun preflight.")
    current_runtime = runtime_info()
    preflight_runtime = data.get("runtime", {})
    for key in ("python", "torch", "torch_cuda", "triton", "timm", "gpu", "gpu_memory_gb"):
        if preflight_runtime.get(key) != current_runtime.get(key):
            raise RuntimeError(
                f"Preflight runtime mismatch for {key}: "
                f"{preflight_runtime.get(key)!r} != {current_runtime.get(key)!r}"
            )
    expected_device = f"cuda:{device}" if str(device).isdigit() else str(device)
    if data.get("batch") != batch or data.get("device") != expected_device:
        raise RuntimeError(
            f"Preflight batch/device mismatch: expected {batch}/{expected_device}, "
            f"found {data.get('batch')}/{data.get('device')}"
        )
    dataset_info = data.get("dataset", {})
    if dataset_info.get("id") != manifest["dataset_id"] or int(dataset_info.get("nc", -1)) != manifest["nc"]:
        raise RuntimeError(
            f"Preflight dataset mismatch: {dataset_info.get('id')}/nc={dataset_info.get('nc')} "
            f"vs {manifest['dataset_id']}/nc={manifest['nc']}"
        )
    rows = data.get("results", [])
    if [row.get("id") for row in rows] != manifest["experiment_order"] or any(row.get("status") != "ok" for row in rows):
        raise RuntimeError("Preflight JSON does not show all manifest-listed M2 models passing full forward/backward.")


def run_command(command, log_path, env):
    global CURRENT_CHILD
    command = [str(x) for x in command]
    print("$ " + shlex.join(command), flush=True)
    log_path = Path(log_path)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("x", encoding="utf-8") as log:
        log.write("$ " + shlex.join(command) + "\n")
        log.flush()
        process = subprocess.Popen(
            command,
            cwd=ROOT,
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
            start_new_session=True,
        )
        CURRENT_CHILD = process
        try:
            for line in process.stdout:
                sys.stdout.write(line)
                sys.stdout.flush()
                log.write(line)
                log.flush()
            code = process.wait()
        finally:
            CURRENT_CHILD = None
    if code != 0:
        raise subprocess.CalledProcessError(code, command)


def copy_verified(source, target):
    source = Path(source)
    target = Path(target)
    if target.exists():
        raise FileExistsError(target)
    temporary = target.with_name(target.name + ".tmp")
    shutil.copy2(source, temporary)
    source_sha = sha256_file(source)
    target_sha = sha256_file(temporary)
    if source_sha != target_sha:
        temporary.unlink(missing_ok=True)
        raise RuntimeError(f"SHA256 mismatch while archiving {source}")
    temporary.replace(target)
    return {
        "source": relative_to_root(source),
        "path": relative_to_root(target),
        "sha256": target_sha,
        "bytes": target.stat().st_size,
    }


def write_milestones_csv(results_csv, target, epochs):
    with Path(results_csv).open(newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        fieldnames = [name.strip() for name in reader.fieldnames]
        rows = [
            {key.strip(): (value.strip() if isinstance(value, str) else value)
             for key, value in row.items()}
            for row in reader
        ]
    if len(rows) != epochs:
        raise RuntimeError(f"Expected {epochs} rows in {results_csv}, found {len(rows)}")
    observed_epochs = [float(row["epoch"]) for row in rows]
    if observed_epochs != list(range(1, epochs + 1)):
        raise RuntimeError(f"Unexpected epoch sequence in {results_csv}: {observed_epochs[:5]}...{observed_epochs[-3:]}")
    by_epoch = {int(epoch): row for epoch, row in zip(observed_epochs, rows)}
    output_fields = ["completed_epoch"] + fieldnames
    with Path(target).open("x", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=output_fields)
        writer.writeheader()
        for epoch in milestone_epochs(epochs):
            writer.writerow({"completed_epoch": epoch, **by_epoch[epoch]})


def archive_run(exp_id, run_name, run_dir, manifest, batch, workers, device,
                runtime, log_root, preflight_path, evaluation_dirs):
    epochs = manifest["training"]["epochs"]
    milestones = milestone_epochs(epochs)
    run_dir = Path(run_dir)
    best = run_dir / "weights/best.pt"
    last = run_dir / "weights/last.pt"
    results_csv = run_dir / "results.csv"
    for required in (best, last, results_csv):
        if not required.is_file():
            raise FileNotFoundError(f"{exp_id}: missing {required}")
    milestone_sources = {epoch: run_dir / "weights" / f"epoch{epoch}.pt" for epoch in milestones}
    missing = [str(path) for path in milestone_sources.values() if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"{exp_id}: missing scheduled checkpoints: " + ", ".join(missing))
    # Load our own checkpoint tensors on CPU in a short-lived process.
    code = """
import json, sys, torch
from pathlib import Path
sys.path.insert(0, str(Path.cwd()))
checks = json.loads(sys.argv[1])
for expected, path in checks.items():
    checkpoint = torch.load(path, map_location="cpu")
    actual = checkpoint["epoch"] + 1
    if actual != int(expected):
        raise RuntimeError(f"Checkpoint {path}: completed epoch {actual} != {expected}")
    del checkpoint
"""
    subprocess.run([sys.executable, "-c", code,
                    json.dumps({str(e): str(p) for e, p in milestone_sources.items()})],
                   cwd=ROOT, check=True)
    archive_dir = ROOT / "weights" / manifest["dataset_id"] / run_name
    if archive_dir.exists():
        raise FileExistsError(archive_dir)
    archive_dir.mkdir(parents=True, exist_ok=False)
    archived_best = copy_verified(best, archive_dir / "best.pt")
    archived_last = copy_verified(last, archive_dir / "last.pt")
    milestone_weights = {}
    for epoch in milestones:
        record = copy_verified(milestone_sources[epoch], archive_dir / f"epoch{epoch}.pt")
        record["completed_epoch"] = epoch
        milestone_weights[str(epoch)] = record
    milestones_csv = archive_dir / "milestones.csv"
    write_milestones_csv(results_csv, milestones_csv, epochs)
    archived_args = copy_verified(run_dir / "args.yaml", archive_dir / "args.yaml")
    archived_results_csv = archive_dir / "results.csv"
    copy_verified(results_csv, archived_results_csv)
    val_record, test_record = evaluation_dirs
    archive = {
        "id": exp_id,
        "display_name": exp_id + "-local",
        "location": "local",
        "run_name": run_name,
        "model_yaml": relative_to_root(manifest["models"][exp_id]),
        "data_yaml": relative_to_root(manifest["data_yaml"]),
        "config": relative_to_root(manifest["config_path"]),
        "run_dir": relative_to_root(run_dir),
        "epochs": epochs,
        "batch": batch,
        "workers": workers,
        "device": str(device),
        "runtime": runtime,
        "weights": {
            "best": archived_best,
            "last": archived_last,
            "milestones": milestone_weights,
        },
        "metrics": {
            "full_results_csv": relative_to_root(archived_results_csv),
            "milestones_csv": relative_to_root(milestones_csv),
            "milestone_completed_epochs": milestones,
        },
        "checkpoint_schedule": {
            "total_epochs": epochs,
            "through_completed_epoch": min(140, epochs),
            "initial_interval_epochs": 20,
            "after_140_interval_epochs": 5,
            "completed_epochs": milestones,
        },
        "args_yaml": archived_args,
        "training_log": relative_to_root(log_root / f"{exp_id}-train.log"),
        "queue_status": relative_to_root(log_root / "status.json"),
        "git_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        "preflight": relative_to_root(preflight_path),
        "evaluation": {
            "val": val_record,
            "test": test_record,
        },
    }
    save_json(archive_dir / "archive.json", archive)
    return archive_dir


def main():
    global CURRENT_CHILD
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=str(DEFAULT_CONFIG),
                        help="Experiment manifest defining dataset, epochs and ordered M2 model paths")
    parser.add_argument("--batch", type=int, default=None)
    parser.add_argument("--workers", type=int, default=None)
    parser.add_argument("--device", default=None)
    parser.add_argument("--log-root", default=None,
                        help="Optional queue log directory under runs/logs/ (default: timestamped name)")
    parser.add_argument("--dry-run", action="store_true",
                        help="Run train.py --formal --dry-run for all models; do not train.")
    parser.add_argument("--skip-preflight", action="store_true",
                        help="Reuse a passed preflight JSON; requires --preflight-json.")
    parser.add_argument("--preflight-json", default=None,
                        help="JSON produced by check_method2_models.py for this config/batch/device.")
    args = parser.parse_args()

    manifest = load_manifest(args.config)
    training = manifest["training"]
    epochs = training["epochs"]
    batch = int(args.batch if args.batch is not None else training.get("batch", 4))
    workers = int(args.workers if args.workers is not None else training.get("workers", 1))
    device = str(args.device if args.device is not None else training.get("device", "0"))
    if batch <= 0 or workers < 0:
        raise SystemExit("batch must be >0 and workers must be >=0.")

    common_train_args = [
        "--formal",
        "--data", relative_to_root(manifest["data_yaml"]),
        "--epochs", str(epochs),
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
        "--val-period", "1",
    ]

    if args.dry_run:
        for exp_id in manifest["experiment_order"]:
            command = [
                sys.executable, "-u", "train.py",
                *common_train_args,
                "--model", relative_to_root(manifest["models"][exp_id]),
                "--name", make_run_name(exp_id, manifest["dataset_id"], batch, "local", purpose="dry-run"),
                "--dry-run",
            ]
            print("$ " + shlex.join(command), flush=True)
            subprocess.run(command, cwd=ROOT, check=True)
        print(f"[PASS] all {len(manifest['experiment_order'])} train.py formal dry-runs passed; no training was started.")
        return

    run_names = {
        exp_id: make_run_name(exp_id, manifest["dataset_id"], batch, "local")
        for exp_id in manifest["experiment_order"]
    }
    if args.log_root:
        log_root = resolve_root_path(args.log_root)
        if not log_root.is_relative_to((ROOT / "runs/logs").resolve()):
            raise SystemExit("--log-root must be under runs/logs/")
    else:
        queue_prefix = f"method2-{manifest['dataset_id']}-b{batch}-local"
        log_root = ROOT / "runs/logs" / f"{queue_prefix}-{timestamp()}"

    planned_paths = []
    for exp_id in manifest["experiment_order"]:
        run_name = run_names[exp_id]
        planned_paths.extend([
            ROOT / "runs/train" / run_name,
            ROOT / "runs/val" / make_evaluation_name(run_name, "best", "val"),
            ROOT / "runs/val" / make_evaluation_name(run_name, "best", "test"),
            ROOT / "weights" / manifest["dataset_id"] / run_name,
        ])
    collisions = [str(path) for path in planned_paths if path.exists()]
    if log_root.exists():
        unexpected = [path.name for path in log_root.iterdir() if path.name != "queue.log"]
        if unexpected:
            collisions.append(str(log_root))
    if collisions:
        raise SystemExit("Refusing to overwrite existing paths:\n" + "\n".join(collisions))

    preflight_path = None
    if args.skip_preflight:
        if not args.preflight_json:
            raise SystemExit("--skip-preflight requires --preflight-json from check_method2_models.py.")
        preflight_path = resolve_root_path(args.preflight_json)
        if not preflight_path.is_file():
            raise FileNotFoundError(f"Preflight JSON not found: {preflight_path}")
        validate_preflight(json.loads(preflight_path.read_text(encoding="utf-8")), manifest, batch, device)

    log_root.mkdir(parents=True, exist_ok=True)
    status_path = log_root / "status.json"
    if status_path.exists():
        raise FileExistsError(status_path)
    lock_path = ROOT / "runs/local-series.lock"
    lock = lock_path.open("a")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        raise SystemExit("Another local series queue is already running (runs/local-series.lock).")

    runtime = runtime_info()
    source_paths = [
        Path(__file__).resolve(),
        ROOT / "scripts/check_method2_models.py",
        ROOT / "scripts/experiment_names.py",
        ROOT / "train.py",
        ROOT / "val.py",
        ROOT / "ultralytics/engine/trainer.py",
        ROOT / "ultralytics/nn/tasks.py",
        ROOT / "ultralytics/nn/extra_modules/block.py",
        ROOT / "ultralytics/nn/extra_modules/transformer.py",
        manifest["config_path"],
        manifest["data_yaml"],
        *manifest["models"].values(),
    ]
    status = {
        "run_tag": log_root.name,
        "state": "preflight",
        "started_at": now(),
        "pid": os.getpid(),
        "python": sys.executable,
        "command": [sys.executable, *sys.argv],
        "cwd": str(ROOT),
        "location": "local",
        "config": relative_to_root(manifest["config_path"]),
        "dataset": relative_to_root(manifest["data_yaml"]),
        "dataset_id": manifest["dataset_id"],
        "epochs": epochs,
        "batch": batch,
        "workers": workers,
        "device": device,
        "imgsz": 640,
        "seed": 0,
        "amp": False,
        "deterministic": True,
        "checkpoint_schedule": {
            "total_epochs": epochs, "through_completed_epoch": min(140, epochs),
            "initial_interval_epochs": 20, "after_140_interval_epochs": 5,
            "completed_epochs": milestone_epochs(epochs),
        },
        "runtime": runtime,
        "git_commit": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True, stderr=subprocess.DEVNULL
        ).strip(),
        "source_sha256": {relative_to_root(path): sha256_file(path) for path in source_paths},
        "preflight": {"path": None, "log": relative_to_root(log_root / "preflight.log")},
        "experiments": [
            {"id": exp_id, "state": "pending", "run_name": run_names[exp_id],
             "run_dir": relative_to_root(ROOT / "runs/train" / run_names[exp_id]), "stages": []}
            for exp_id in manifest["experiment_order"]
        ],
    }

    def save_status():
        save_json(status_path, status)

    def stop(signum, _frame):
        if CURRENT_CHILD is not None and CURRENT_CHILD.poll() is None:
            try:
                os.killpg(CURRENT_CHILD.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
        status["state"] = "interrupted"
        status["ended_at"] = now()
        for exp in status["experiments"]:
            if exp["state"] not in ("pending", "completed"):
                exp["state"] = "interrupted"
            for stage in exp["stages"]:
                if stage.get("status") == "running":
                    stage["status"] = "interrupted"
                    stage["ended_at"] = now()
        save_status()
        raise SystemExit(128 + signum)

    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    save_status()

    env = os.environ.copy()
    env.update(OMP_NUM_THREADS="4", PYTHONUNBUFFERED="1", TZ="Asia/Shanghai", WANDB_MODE="disabled")

    try:
        if args.skip_preflight:
            shutil.copy2(preflight_path, log_root / "preflight.json")
            preflight_path = log_root / "preflight.json"
            print(f"[preflight] Reused passed report: {relative_to_root(preflight_path)}", flush=True)
        else:
            preflight_path = log_root / "preflight.json"
            preflight_command = [
                sys.executable, "-u", "scripts/check_method2_models.py",
                "--config", relative_to_root(manifest["config_path"]),
                "--batch", str(batch),
                "--device", device,
                "--json-out", relative_to_root(preflight_path),
            ]
            run_command(preflight_command, log_root / "preflight.log", env)
            validate_preflight(json.loads(preflight_path.read_text(encoding="utf-8")), manifest, batch, device)
        status["preflight"] = {
            "path": relative_to_root(preflight_path),
            "log": relative_to_root(log_root / "preflight.log"),
        }
        status["state"] = "training"
        save_status()

        for exp in status["experiments"]:
            exp_id = exp["id"]
            run_name = exp["run_name"]
            run_dir = ROOT / "runs/train" / run_name

            def execute_stage(label, command):
                stage = {
                    "label": label,
                    "status": "running",
                    "started_at": now(),
                    "command": [str(x) for x in command],
                    "cwd": str(ROOT),
                    "log": relative_to_root(log_root / f"{exp_id}-{label}.log"),
                }
                exp["stages"].append(stage)
                save_status()
                print(f"[{now()}] START {exp_id} {label}", flush=True)
                try:
                    run_command(command, log_root / f"{exp_id}-{label}.log", env)
                except BaseException as error:
                    stage["status"] = "failed"
                    stage["returncode"] = getattr(error, "returncode", None)
                    stage["ended_at"] = now()
                    save_status()
                    raise
                stage["status"] = "completed"
                stage["returncode"] = 0
                stage["ended_at"] = now()
                save_status()
                print(f"[{now()}] DONE  {exp_id} {label}", flush=True)

            exp["state"] = "training"
            save_status()
            train_command = [
                sys.executable, "-u", "train.py",
                *common_train_args,
                "--model", relative_to_root(manifest["models"][exp_id]),
                "--name", run_name,
            ]
            execute_stage("train", train_command)

            best = run_dir / "weights/best.pt"
            if not best.is_file():
                raise FileNotFoundError(f"{exp_id}: missing {best}")

            exp["state"] = "evaluating_val"
            save_status()
            val_name = make_evaluation_name(run_name, "best", "val")
            val_command = [
                sys.executable, "-u", "val.py",
                "--weights", relative_to_root(best),
                "--data", relative_to_root(manifest["data_yaml"]),
                "--split", "val",
                "--batch", str(batch),
                "--imgsz", "640",
                "--workers", str(workers),
                "--device", device,
                "--name", val_name,
            ]
            execute_stage("val", val_command)
            val_dir = ROOT / "runs/val" / val_name
            val_paper = val_dir / "paper_data.txt"
            if not val_paper.is_file():
                raise FileNotFoundError(f"{exp_id}: val paper_data.txt not found: {val_paper}")
            val_record = {
                "dir": relative_to_root(val_dir),
                "paper_data": relative_to_root(val_paper),
                "log": relative_to_root(log_root / f"{exp_id}-val.log"),
            }

            exp["state"] = "evaluating_test"
            save_status()
            test_name = make_evaluation_name(run_name, "best", "test")
            test_command = [
                sys.executable, "-u", "val.py",
                "--weights", relative_to_root(best),
                "--data", relative_to_root(manifest["data_yaml"]),
                "--split", "test",
                "--batch", str(batch),
                "--imgsz", "640",
                "--workers", str(workers),
                "--device", device,
                "--name", test_name,
            ]
            execute_stage("test", test_command)
            test_dir = ROOT / "runs/val" / test_name
            test_paper = test_dir / "paper_data.txt"
            if not test_paper.is_file():
                raise FileNotFoundError(f"{exp_id}: test paper_data.txt not found: {test_paper}")
            test_record = {
                "dir": relative_to_root(test_dir),
                "paper_data": relative_to_root(test_paper),
                "log": relative_to_root(log_root / f"{exp_id}-test.log"),
            }

            exp["state"] = "archiving"
            save_status()
            archive_dir = archive_run(
                exp_id, run_name, run_dir, manifest, batch, workers, device,
                runtime, log_root, preflight_path, (val_record, test_record),
            )
            exp["state"] = "completed"
            exp["completed_at"] = now()
            exp["archive"] = relative_to_root(archive_dir / "archive.json")
            exp["val_dir"] = val_record["dir"]
            exp["test_dir"] = test_record["dir"]
            save_status()
            print(f"[COMPLETE] {exp_id}: train + val + test + SHA256 archive passed.", flush=True)

        status["state"] = "completed"
        status["completed_at"] = now()
        save_status()
        print(f"[PASS] all {len(manifest['experiment_order'])} M2 experiments completed ({epochs} epochs each). Status: {status_path}", flush=True)
    except BaseException as exc:
        if status.get("state") != "interrupted":
            status["state"] = "failed"
            status["error"] = f"{type(exc).__name__}: {exc}"
            status["failed_at"] = now()
            for exp in status["experiments"]:
                if exp["state"] not in ("completed", "pending"):
                    status["failed_stage"] = f"{exp['id']}:{exp['state']}"
                    exp["state"] = "failed"
                    exp["error"] = status["error"]
            save_status()
        raise


if __name__ == "__main__":
    main()
