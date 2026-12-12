#!/usr/bin/env python
"""串行运行本地 insulator 四分类预实验，保留独立日志和队列状态。"""

import argparse
import fcntl
import hashlib
import json
import os
import shlex
import signal
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'configs/datasets/insulator-4cls-no-glassdirty.yaml'
MODEL_DIR = ROOT / 'configs/experiments/method1-epri/models'
EXPERIMENTS = [
    ('M1-100', 'M1-100-c2f-lglb.yaml'),
    ('M1-010', 'M1-010-rfpn.yaml'),
    ('M1-000', 'M1-000-rtdetr-r18.yaml'),
]


def now():
    return datetime.now().astimezone().isoformat(timespec='seconds')


def save_status(path, state):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(state, indent=2, ensure_ascii=False) + '\n')
    temporary.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--batch', type=int, default=4)
    parser.add_argument('--workers', type=int, default=1)
    parser.add_argument('--device', default='0')
    parser.add_argument('--output', type=Path, required=True, help='runs/logs/ 下的队列日志与状态目录')
    parser.add_argument('--dry-run', action='store_true')
    args = parser.parse_args()
    if args.batch <= 0 or args.workers < 0:
        parser.error('batch 必须 >0，workers 必须 >=0')

    output = args.output.resolve()
    if not output.is_relative_to((ROOT / 'runs/logs').resolve()):
        parser.error('--output 必须位于 runs/logs/ 下，参见 docs/reference/project-layout.md')
    data_nc = yaml.safe_load(DATA.read_text())['nc']
    jobs = []
    for exp_id, filename in EXPERIMENTS:
        model = MODEL_DIR / filename
        if yaml.safe_load(model.read_text())['nc'] != data_nc:
            parser.error(f'{exp_id} 与数据类别数不一致')
        name = f'local-{exp_id}-insulator-4cls-no-glassdirty-b{args.batch}'
        run = ROOT / 'runs/train' / name
        if run.exists():
            parser.error(f'输出目录已存在，停止以避免混淆：{run}')
        command = [
            sys.executable, '-u', str(ROOT / 'train.py'), '--formal',
            '--model', str(model), '--data', str(DATA),
            '--epochs', '220', '--imgsz', '640',
            '--batch', str(args.batch), '--workers', str(args.workers),
            '--device', args.device, '--val-period', '1', '--name', name,
        ]
        jobs.append({'id': exp_id, 'status': 'pending', 'command': command,
                     'output': str(run), 'log': str(output / f'{exp_id}.log')})
        print(shlex.join(command), flush=True)
    if args.dry_run:
        return 0

    output.mkdir(parents=True, exist_ok=True)
    status_path = output / 'status.json'
    if status_path.exists():
        parser.error(f'队列状态已存在：{status_path}')
    lock_path = ROOT / 'runs/local-series.lock'
    lock = lock_path.open('a')
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        parser.error('已有本地队列正在运行')

    source_files = [ROOT / 'train.py', DATA, Path(__file__).resolve()]
    source_files.extend(MODEL_DIR / filename for _, filename in EXPERIMENTS)
    state = {
        'status': 'running', 'pid': os.getpid(), 'started_at': now(),
        'batch': args.batch, 'workers': args.workers, 'epochs': 220,
        'imgsz': 640, 'amp': False, 'data': str(DATA), 'jobs': jobs,
        'sha256': {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
                   for p in source_files},
    }
    save_status(status_path, state)
    env = os.environ.copy()
    env.update(OMP_NUM_THREADS='4', PYTHONUNBUFFERED='1',
               TZ='Asia/Shanghai', WANDB_MODE='disabled')
    child = None

    def stop(signum, _frame):
        if child is not None and child.poll() is None:
            os.killpg(child.pid, signal.SIGTERM)
        state['status'] = 'interrupted'
        state['ended_at'] = now()
        for job in jobs:
            if job['status'] == 'running':
                job['status'] = 'interrupted'
        save_status(status_path, state)
        raise SystemExit(128 + signum)

    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    for job in jobs:
        job.update(status='running', started_at=now())
        print(f"[{now()}] START {job['id']} | log={job['log']}", flush=True)
        with Path(job['log']).open('xb') as stream:
            child = subprocess.Popen(job['command'], cwd=ROOT, env=env,
                                     stdin=subprocess.DEVNULL, stdout=stream,
                                     stderr=subprocess.STDOUT, start_new_session=True)
            job['pid'] = child.pid
            save_status(status_path, state)
            returncode = child.wait()
        job.update(status='completed' if returncode == 0 else 'failed',
                   returncode=returncode, ended_at=now())
        save_status(status_path, state)
        print(f"[{now()}] {job['status'].upper()} {job['id']} | exit={returncode}",
              flush=True)
    state['status'] = ('completed' if all(j['status'] == 'completed' for j in jobs)
                       else 'completed_with_failures')
    state['ended_at'] = now()
    save_status(status_path, state)
    print(f"[{now()}] {state['status']} | {status_path}", flush=True)
    return 0 if state['status'] == 'completed' else 1


if __name__ == '__main__':
    sys.exit(main())
