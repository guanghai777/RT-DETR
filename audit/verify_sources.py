"""Verify the source inventory without importing the framework or writing caches."""

import hashlib
import json
from pathlib import Path
import re
import subprocess

ROOT = Path(__file__).resolve().parents[1]


def main():
    manifest = json.loads((ROOT / "audit/source_manifest.json").read_text())
    tracked = set(subprocess.check_output(
        ["git", "ls-files", "-z"], cwd=ROOT).decode().rstrip("\0").split("\0"))
    forbidden_parts = {"__pycache__", ".git", "runs", "datasets", "weights", "dist", "build"}
    forbidden_suffixes = {".pyc", ".pyo", ".so", ".whl", ".o", ".obj", ".a", ".pt", ".pth", ".ckpt", ".log"}
    sensitive = re.compile(
        rb"/home/[^/\s]+/|/root/(?:autodl-tmp|project)/|/Users/[^/\s]+/|"
        rb"gh[pousr]_[A-Za-z0-9]{30,}|github_pat_[A-Za-z0-9_]{30,}|"
        rb"sk-[A-Za-z0-9]{32,}|-----BEGIN (?:RSA |OPENSSH |EC )?PRIVATE KEY-----")
    paths = set()
    python_count = 0
    for entry in manifest["files"]:
        name = entry["path"]
        path = ROOT / name
        assert name in tracked, f"Not in Git index: {name}"
        assert name not in paths, f"Duplicate inventory entry: {name}"
        paths.add(name)
        assert not forbidden_parts.intersection(Path(name).parts), name
        assert path.suffix not in forbidden_suffixes, name
        assert not path.is_symlink(), f"Unexpected symlink: {name}"
        raw = path.read_bytes()
        assert len(raw) == entry["bytes"], f"Size changed: {name}"
        assert hashlib.sha256(raw).hexdigest() == entry["sha256"], f"Hash changed: {name}"
        assert not sensitive.search(raw), f"Possible private material: {name}"
        if path.suffix == ".py":
            compile(raw, name, "exec")
            python_count += 1
    for name in manifest["p0_source_files"]:
        assert name in paths, f"P0 source missing: {name}"
    evidence = json.loads((ROOT / "audit/runtime_probe.json").read_text())
    for module in evidence["loaded_nn_modules"]:
        name = module["source"].removeprefix("<repo>/")
        assert name in paths, f"Runtime import source missing: {name}"
        assert hashlib.sha256((ROOT / name).read_bytes()).hexdigest() == module["sha256"], name
    for section in ("symbols", "registry"):
        for symbol in evidence[section].values():
            name = symbol["source"].removeprefix("<repo>/")
            assert name in paths, f"Symbol source missing: {name}"
            assert symbol["definition_lines"], symbol
    assert evidence["lsblock_alias_is_lsnet_Block"]
    assert evidence["checks"]["SKA_cuda"]["forward_and_gradients_match_unfold"]
    assert evidence["checks"]["dpb_20x20"]["actual_heads"] == 8
    assert "expected_error" in evidence["checks"]["dpb_16x16"]
    print(f"PASS: {len(paths)} source/support files; {python_count} Python syntax checks; "
          f"{len(evidence['loaded_nn_modules'])} runtime nn imports; all P0 symbol sources present.")


if __name__ == "__main__":
    main()
