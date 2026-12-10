"""四类本机001/111串行训练、独立评价与关键权重归档。"""
import argparse
import csv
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
from train_local_milestones import sha256

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'configs/datasets/insulator-4cls-no-glassdirty.yaml'
MODELS = ROOT / 'configs/experiments/method1-epri/models'
EXPERIMENTS = [('M1-001', 'M1-001-lrsa.yaml'), ('M1-111', 'M1-111-full.yaml')]
OUT = ROOT / 'runs/local-series-20261208-001-111'
ANALYSIS = ROOT / 'runs/analysis/insulator-local-followup-20261208'


def now():
    return datetime.now().astimezone().isoformat(timespec='seconds')


def archive(job):
    run = Path(job['output'])
    dest = ROOT / 'weights/insulator-4cls-no-glassdirty'
    records = []
    for ck in ['best', 'last']:
        source = run / 'weights' / f'{ck}.pt'
        target = dest / f"{job['id']}-local-{ck}.pt"
        if not target.exists():
            os.link(source, target)
        else:
            assert source.samefile(target)
        digest = sha256(source)
        assert sha256(target) == digest
        records.append({'checkpoint': ck, 'path': str(target), 'sha256': digest,
                        'bytes': target.stat().st_size})
    milestones = json.loads((run / 'milestones.json').read_text())
    assert [r['completed_epoch'] for r in milestones] == list(range(20, 221, 20))
    (ANALYSIS / f"{job['id']}-archive.json").write_text(json.dumps(
        {'experiment': job['id'] + '-local', 'weights': records, 'milestones': milestones}, indent=2) + '\n')
    # Preserve each split in an independent machine-readable file.
    for split in ['val', 'test']:
        if not all((ANALYSIS / f"{job['id']}-{ck}-{split}.json").exists() for ck in ['best', 'last']):
            continue
        results = [json.loads((ANALYSIS / f"{job['id']}-{ck}-{split}.json").read_text())
                   for ck in ['best', 'last']]
        rows = [{'experiment': job['id'] + '-local', 'location': '本机', 'training_batch': 4,
                 'checkpoint': d['checkpoint'], **d['overall']} for d in results]
        with (ANALYSIS / f"{job['id']}-overall-{split}.csv").open('w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dry-run', action='store_true')
    args = parser.parse_args()
    jobs = []
    for exp, model in EXPERIMENTS:
        assert yaml.safe_load((MODELS / model).read_text())['nc'] == yaml.safe_load(DATA.read_text())['nc'] == 4
        name = f'local-{exp}-insulator-4cls-no-glassdirty-b4'
        run = ROOT / 'runs/train' / name
        assert not run.exists(), run
        command = [sys.executable, '-u', str(ROOT / 'scripts/train_local_milestones.py'), '--formal',
                   '--model', str(MODELS / model), '--data', str(DATA), '--epochs', '220',
                   '--imgsz', '640', '--batch', '4', '--workers', '1', '--device', '0',
                   '--val-period', '1', '--name', name]
        jobs.append({'id': exp, 'status': 'pending', 'command': command, 'output': str(run),
                     'log': str(ROOT / 'runs/logs' / (name + '.log')), 'stages': []})
        print(shlex.join(command), flush=True)
    if args.dry_run:
        return
    OUT.mkdir(parents=True, exist_ok=True)
    ANALYSIS.mkdir(parents=True, exist_ok=True)
    (ROOT / 'runs/logs').mkdir(parents=True, exist_ok=True)
    assert not (OUT / 'status.json').exists()
    lock = (ROOT / 'runs/local-series.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    env = os.environ.copy()
    env.update(OMP_NUM_THREADS='4', PYTHONUNBUFFERED='1', TZ='Asia/Shanghai', WANDB_MODE='disabled')
    source = [Path(__file__), ROOT/'scripts/train_local_milestones.py', ROOT/'train.py', ROOT/'val.py', ROOT/'scripts/evaluate_local_insulator.py', DATA]
    source += [MODELS / m for _, m in EXPERIMENTS]
    state = {'status': 'running', 'pid': os.getpid(), 'started_at': now(), 'batch': 4, 'workers': 1,
             'imgsz': 640, 'epochs': 220, 'seed': 0, 'amp': False, 'milestone_period_completed_epochs': 20,
             'data': str(DATA), 'jobs': jobs, 'source_sha256': {str(p): sha256(p) for p in source}}
    child = None

    def save():
        p = OUT / 'status.tmp'
        p.write_text(json.dumps(state, indent=2, ensure_ascii=False) + '\n')
        p.replace(OUT / 'status.json')

    def stop(sig, _):
        if child is not None and child.poll() is None:
            os.killpg(child.pid, signal.SIGTERM)
        state.update(status='interrupted', ended_at=now())
        save()
        raise SystemExit(128 + sig)

    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    save()

    def execute(job, label, command, log):
        nonlocal child
        stage = {'label': label, 'status': 'running', 'started_at': now(), 'command': command, 'log': str(log)}
        job['stages'].append(stage)
        with Path(log).open('xb') as stream:
            child = subprocess.Popen(command, cwd=ROOT, env=env, stdin=subprocess.DEVNULL,
                                     stdout=stream, stderr=subprocess.STDOUT, start_new_session=True)
            stage['pid'] = child.pid
            save()
            code = child.wait()
        stage.update(status='completed' if code == 0 else 'failed', returncode=code, ended_at=now())
        save()
        return code == 0

    for job in jobs:
        job.update(status='running', started_at=now())
        save()
        print(now(), 'START', job['id'], flush=True)
        if not execute(job, 'train', job['command'], job['log']):
            job.update(status='failed', ended_at=now())
            save()
            continue
        job['training_completed_at'] = now()
        archive(job)
        ok = True
        for checkpoint in ['best', 'last']:
            for split in ['val', 'test']:
                label = f"{job['id']}-{checkpoint}-{split}"
                cmd = [sys.executable, '-u', str(ROOT / 'scripts/evaluate_local_insulator.py'), job['id'], checkpoint, split, '--output', str(ANALYSIS)]
                ok = execute(job, label, cmd, ANALYSIS / f'{label}.log') and ok
        if ok:
            archive(job)
        job.update(status='completed' if ok else 'evaluation_failed', ended_at=now())
        save()
        print(now(), job['status'], job['id'], flush=True)
    state.update(status='completed' if all(j['status'] == 'completed' for j in jobs) else 'completed_with_failures', ended_at=now())
    save()


if __name__ == '__main__':
    main()
