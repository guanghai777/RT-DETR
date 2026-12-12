#!/usr/bin/env python3
"""将历史日志归位到 runs/logs/legacy，旧位置保留相对符号链接。默认只预览。"""
import argparse
import hashlib
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def open_files():
    """跳过本机进程仍打开的日志，避免干扰写入。"""
    paths = set()
    for process in Path('/proc').iterdir():
        if not process.name.isdigit():
            continue
        try:
            for fd in (process / 'fd').iterdir():
                try:
                    paths.add(fd.resolve())
                except OSError:
                    pass
        except (PermissionError, FileNotFoundError, ProcessLookupError):
            pass
    return paths


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--apply', action='store_true', help='执行迁移；不传则只预览')
    args = parser.parse_args()
    runs = ROOT / 'runs'
    log_root = runs / 'logs'
    manifest = log_root / 'organization-manifest.json'
    records = json.loads(manifest.read_text()) if manifest.exists() else []
    busy = open_files()
    candidates = sorted(p for p in runs.rglob('*.log')
                        if not p.is_symlink() and p.is_file() and log_root not in p.parents)
    moved = skipped = 0
    for source in candidates:
        if source.resolve() in busy:
            print(f'[skip-open] {source.relative_to(ROOT)}')
            skipped += 1
            continue
        target = log_root / 'legacy' / source.relative_to(runs)
        if target.exists() or target.is_symlink():
            raise FileExistsError(f'目标已存在，拒绝覆盖：{target}')
        print(f'{source.relative_to(ROOT)} -> {target.relative_to(ROOT)}')
        if args.apply:
            checksum = digest(source)
            record = {'source': str(source.relative_to(ROOT)),
                      'target': str(target.relative_to(ROOT)),
                      'sha256': checksum, 'bytes': source.stat().st_size}
            target.parent.mkdir(parents=True, exist_ok=True)
            source.rename(target)
            try:
                if digest(target) != checksum:
                    raise RuntimeError(f'SHA256 不一致：{target}')
                source.symlink_to(os.path.relpath(target, source.parent))
            except BaseException:
                target.rename(source)
                raise
            records.append(record)
            # 每个文件落盘，部分中断仍有已完成的迁移清单。
            temporary = manifest.with_suffix('.tmp')
            temporary.write_text(json.dumps(records, ensure_ascii=False, indent=2) + '\n')
            temporary.replace(manifest)
        moved += 1
    print(f'{"moved" if args.apply else "planned"}={moved}, skipped_open={skipped}')


if __name__ == '__main__':
    main()
