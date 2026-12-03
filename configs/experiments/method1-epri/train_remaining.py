#!/usr/bin/env python
"""串行训练 EPRI 剩余三组：M1-100 / M1-010 / M1-001。

- 固定 batch=16、workers=4、imgsz=640、epochs=220
- 每 10 轮验证一次（--val-period 10）
- 每 10 轮打印一次 P/R/mAP50/mAP75/mAP50-95、耗时和剩余时间
- 每组的原始 tqdm 输出单独写到 runs/logs/<ID>-<时间>.log
- 本脚本自己的漂亮进度写到 stdout（用 nohup 时就是 series 日志）

用法（项目根目录）:
    /root/miniconda3/bin/python configs/experiments/method1-epri/train_remaining.py
    ... --dry-run          # 只打印命令，不训练
"""
import argparse
import re
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
DATA = ROOT / 'configs/datasets/EPRI_v11_mirror4.yaml'
MODEL_DIR = ROOT / 'configs/experiments/method1-epri/models'

EXPERIMENTS = [
    ('M1-100', 'C2f_LGLB', 'M1-100-c2f-lglb.yaml'),
    ('M1-010', 'RFPN', 'M1-010-rfpn.yaml'),
    ('M1-001', 'LRSA-AIFI', 'M1-001-lrsa.yaml'),
]

# M1-000 在 AuToDL_3/2 上的实际速度约 52 s/epoch；首轮验证后会自动修正
DEFAULT_SEC_PER_EPOCH = 52.0


def hms(seconds):
    seconds = max(0, int(seconds))
    h, rem = divmod(seconds, 3600)
    m, s = divmod(rem, 60)
    return f'{h:02d}:{m:02d}:{s:02d}' if h else f'{m:02d}:{s:02d}'


def stamp():
    return datetime.now().strftime('%H:%M:%S')


def read_rows(csv_path):
    """读取 results.csv，容忍训练正在写入的半行。"""
    if not csv_path.exists():
        return []
    rows = []
    lines = csv_path.read_text(encoding='utf-8', errors='ignore').splitlines()
    for line in lines[1:]:
        parts = [p.strip() for p in line.split(',')]
        if len(parts) < 14:
            continue
        try:
            rows.append({
                'epoch': int(float(parts[0])),
                'giou': float(parts[1]),
                'cls': float(parts[2]),
                'l1': float(parts[3]),
                'p': float(parts[4]),
                'r': float(parts[5]),
                'mAP50': float(parts[6]),
                'mAP50-95': float(parts[7]),
                'lr': float(parts[12]),
            })
        except ValueError:
            continue
    return rows


def parse_log_metrics(log_path):
    """从原始日志的 `all 100 1517 ...` 行解析含 mAP75 的指标。"""
    if not log_path.exists():
        return None
    text = log_path.read_text(encoding='utf-8', errors='ignore')
    pattern = re.compile(
        r'all\s+\d+\s+\d+\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)')
    matches = pattern.findall(text)
    if not matches:
        return None
    p, r, m50, m75, m5095 = (float(x) for x in matches[-1])
    return p, r, m50, m75, m5095


def gpu_used_mib():
    try:
        out = subprocess.check_output(
            ['nvidia-smi', '--query-gpu=memory.used', '--format=csv,noheader,nounits'],
            text=True, stderr=subprocess.DEVNULL)
        return max(int(x.strip()) for x in out.splitlines() if x.strip())
    except Exception:
        return None


def run_one(exp_id, desc, model_file, args, series_start, remaining_experiments):
    run_dir = ROOT / 'runs/train' / exp_id
    csv_path = run_dir / 'results.csv'
    best_path = run_dir / 'weights/best.pt'

    if best_path.exists():
        print(f'[{stamp()}] [{exp_id}] 已有 best.pt，跳过', flush=True)
        return True
    if run_dir.exists():
        print(f'[{stamp()}] [{exp_id}] runs/train/{exp_id} 已存在但没有 best.pt，'
              f'为避免覆盖，停止。请先移走该目录。', flush=True)
        return False

    log_dir = ROOT / 'runs/logs'
    log_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.now().strftime('%Y%m%d-%H%M%S')
    raw_log = log_dir / f'{exp_id}-{ts}.log'
    cmd = [
        sys.executable, str(ROOT / 'train.py'), '--formal',
        '--model', str(MODEL_DIR / model_file),
        '--data', str(DATA),
        '--batch', str(args.batch),
        '--workers', str(args.workers),
        '--device', str(args.device),
        '--epochs', str(args.epochs),
        '--val-period', str(args.val_period),
        '--name', exp_id,
    ]

    print('=' * 100, flush=True)
    print(f'[{stamp()}] 开始 {exp_id} ({desc})', flush=True)
    print(f'[{stamp()}] batch={args.batch} workers={args.workers} '
          f'epochs={args.epochs} val_period={args.val_period}', flush=True)
    print(f'[{stamp()}] 原始日志: {raw_log.relative_to(ROOT)}', flush=True)
    print(f'[{stamp()}] 首次验证在 epoch {args.val_period}', flush=True)
    print('=' * 100, flush=True)

    if args.dry_run:
        print(' '.join(cmd), flush=True)
        return True

    start = time.time()
    with open(raw_log, 'wb') as f:
        proc = subprocess.Popen(cmd, cwd=ROOT, stdout=f, stderr=subprocess.STDOUT)

    seen = 0
    while proc.poll() is None:
        time.sleep(5)
        rows = read_rows(csv_path)
        while seen < len(rows):
            row = rows[seen]
            seen += 1
            epoch = row['epoch']
            if epoch % args.val_period != 0 and epoch != args.epochs:
                continue

            log_metrics = parse_log_metrics(raw_log)
            if log_metrics:
                p, r, m50, m75, m5095 = log_metrics
            else:
                p, r, m50, m75, m5095 = (row['p'], row['r'], row['mAP50'],
                                         float('nan'), row['mAP50-95'])

            elapsed = time.time() - start
            avg = elapsed / max(epoch, 1)
            eta = avg * (args.epochs - epoch)
            total_eta = eta + avg * args.epochs * remaining_experiments
            m75_txt = 'n/a' if m75 != m75 else f'{m75:.4f}'
            print(
                f'[{stamp()}] [{exp_id}] {epoch:3d}/{args.epochs} | '
                f'giou {row["giou"]:.3f} cls {row["cls"]:.3f} l1 {row["l1"]:.3f} | '
                f'P {p:.3f} R {r:.3f} mAP50 {m50:.4f} mAP75 {m75_txt} mAP50-95 {m5095:.4f} | '
                f'{avg:.1f}s/epoch | elapsed {hms(elapsed)} | ETA {hms(eta)} | '
                f'本系列剩余 {hms(total_eta)}',
                flush=True)

    rc = proc.returncode
    if rc != 0:
        print(f'[{stamp()}] [{exp_id}] 训练失败，返回码 {rc}', flush=True)
        try:
            tail = raw_log.read_text(encoding='utf-8', errors='ignore').splitlines()[-20:]
            print('\n'.join(tail), flush=True)
        except Exception:
            pass
        return False

    rows = read_rows(csv_path)
    if rows:
        best = max(rows, key=lambda x: x['mAP50-95'])
        print(f'[{stamp()}] [{exp_id}] 完成 | best epoch={best["epoch"]} '
              f'P {best["p"]:.4f} R {best["r"]:.4f} mAP50 {best["mAP50"]:.4f} '
              f'mAP50-95 {best["mAP50-95"]:.4f} | {best_path.relative_to(ROOT)}',
              flush=True)
    print(f'[{stamp()}] [{exp_id}] 总耗时 {hms(time.time() - start)}', flush=True)
    return True


def main():
    parser = argparse.ArgumentParser(description='串行训练 EPRI 剩余三组')
    parser.add_argument('--batch', type=int, default=16)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--device', default='0')
    parser.add_argument('--epochs', type=int, default=220)
    parser.add_argument('--val-period', type=int, default=10)
    parser.add_argument('--dry-run', action='store_true')
    args = parser.parse_args()

    used = gpu_used_mib()
    if not args.dry_run and used is not None and used > 1000:
        print(f'GPU 当前已占用 {used} MiB，先停止其他训练再运行本脚本。', flush=True)
        sys.exit(1)

    series_start = time.time()
    print('=' * 100, flush=True)
    print(f'[{stamp()}] EPRI 剩余实验串行训练', flush=True)
    print(f'[{stamp()}] 顺序: ' + ' -> '.join(x[0] for x in EXPERIMENTS), flush=True)
    print(f'[{stamp()}] 每组 epochs={args.epochs}, val_period={args.val_period}, '
          f'batch={args.batch}, workers={args.workers}', flush=True)
    print(f'[{stamp()}] 初始估算: 约 {hms(DEFAULT_SEC_PER_EPOCH * args.epochs * len(EXPERIMENTS))} '
          f'（首轮验证后按实际速度修正）', flush=True)
    print('=' * 100, flush=True)

    for idx, (exp_id, desc, model_file) in enumerate(EXPERIMENTS):
        remaining = len(EXPERIMENTS) - idx - 1
        if not run_one(exp_id, desc, model_file, args, series_start, remaining):
            print(f'[{stamp()}] 系列中止于 {exp_id}', flush=True)
            sys.exit(1)

    print('=' * 100, flush=True)
    print(f'[{stamp()}] 三组全部完成，总耗时 {hms(time.time() - series_start)}', flush=True)
    print(f'[{stamp()}] 权重: runs/train/M1-100/weights/best.pt, '
          f'runs/train/M1-010/weights/best.pt, runs/train/M1-001/weights/best.pt', flush=True)
    print('=' * 100, flush=True)


if __name__ == '__main__':
    main()
