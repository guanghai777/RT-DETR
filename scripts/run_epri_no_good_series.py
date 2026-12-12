#!/usr/bin/env python
"""本机 EPRI no-good 方法1串行训练、best val/test评价及最终权重归档。"""
import argparse
import csv
import fcntl
import hashlib
import json
import os
import runpy
import shlex
import shutil
import signal
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

from experiment_names import make_evaluation_name, make_run_name

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
CONFIG = ROOT / 'configs/experiments/method1-epri-no-good'
DATA = ROOT / 'configs/datasets/EPRI_v11_mirror4_no_good.yaml'
QUEUE = ROOT / 'runs/logs/epri-no-good-method1-local-20261210'
ARCHIVE = ROOT / 'weights/EPRI_v11_mirror4_no_good'
REPORT = ROOT / 'docs/reports/method1-epri-no-good-local.md'
FIGURES = ROOT / 'docs/assets/epri-no-good-method1-local'
EXPERIMENTS = [
    ('M1-000', 'M1-000-rtdetr-r18.yaml'),
    ('M1-111', 'M1-111-full.yaml'),
    ('M1-100', 'M1-100-c2f-lglb.yaml'),
    ('M1-010', 'M1-010-rfpn.yaml'),
    ('M1-001', 'M1-001-lrsa.yaml'),
]
METRICS = ['P', 'R', 'F1', 'mAP50', 'mAP75', 'mAP50-95']


def now():
    return datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(timespec='seconds')


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def write_json(path, data):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(data, indent=2, ensure_ascii=False) + '\n')
    temporary.replace(path)


def write_csv(path, rows):
    if rows:
        with path.open('w', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


def run_dir(exp):
    return ROOT / 'runs/train' / make_run_name(exp, DATA.stem, 4, 'local')


def archive_file(source, target):
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        raise FileExistsError(target)
    # 独立副本；不与训练过程后续可能写入的文件共享 inode。
    temporary = target.with_suffix('.tmp')
    shutil.copy2(source, temporary)
    sha = digest(source)
    if digest(temporary) != sha:
        raise RuntimeError(f'SHA256 mismatch: {source}')
    temporary.replace(target)
    return {'source': str(source), 'archive': str(target), 'sha256': sha,
            'bytes': target.stat().st_size}


def train(exp, resume=None):
    model = dict(EXPERIMENTS)[exp]
    sys.argv = [str(ROOT / 'train.py'), '--formal', '--model', str(CONFIG / 'models' / model),
                '--data', str(DATA), '--epochs', '220', '--imgsz', '640', '--batch', '4',
                '--workers', '1', '--device', '0', '--val-period', '1', '--name', run_dir(exp).name]
    if resume:
        sys.argv += ['--resume', str(resume)]
    print('[native train command]', shlex.join([sys.executable, *sys.argv]), flush=True)
    runpy.run_path(sys.argv[0], run_name='__main__')


def evaluate(exp, split):
    import numpy as np
    import torch
    from ultralytics.utils.callbacks.base import default_callbacks
    capture = {}

    def collect(validator):
        capture.update(images=int(validator.seen),
                       support=np.asarray(validator.nt_per_class).astype(int).tolist())

    default_callbacks['on_val_end'].append(collect)
    run = run_dir(exp)
    weights = run / 'weights/best.pt'
    output = ROOT / 'runs/val' / make_evaluation_name(run.name, 'best', split)
    if output.exists():
        raise FileExistsError(output)
    sys.argv = [str(ROOT / 'val.py'), '--weights', str(weights), '--data', str(DATA),
                '--split', split, '--batch', '4', '--workers', '1', '--imgsz', '640', '--name', output.name]
    command = [sys.executable, *sys.argv]
    print('[native evaluation command]', shlex.join(command), flush=True)
    ns = runpy.run_path(sys.argv[0], run_name='__main__')
    result = ns['result']
    box = result.box
    ids = np.asarray(box.ap_class_index, dtype=int)
    if ids.tolist() != [0, 1, 2]:
        raise RuntimeError(f'评价类别不完整: {ids}')
    inventory = json.loads((QUEUE / 'dataset-inventory.json').read_text())
    if capture != inventory[split]:
        raise RuntimeError(f'评价数据与预检查不一致: {capture} vs {inventory[split]}')
    per_class = []
    for i, class_id in enumerate(ids):
        per_class.append({'class_id': int(class_id), 'class': result.names[int(class_id)],
                          'support': capture['support'][int(class_id)],
                          'P': float(box.p[i]), 'R': float(box.r[i]), 'F1': float(box.f1[i]),
                          'mAP50': float(box.ap50[i]), 'mAP75': float(box.all_ap[i, 5]),
                          'mAP50-95': float(box.ap[i])})
    overall = {k: float(np.mean([r[k] for r in per_class])) for k in METRICS}
    defect = {k: float(np.mean([r[k] for r in per_class if r['class'] in ['broken', 'flash']]))
              for k in METRICS}
    record = {'experiment': exp + '-local', 'location': '本机', 'training_batch': 4,
              'split': split, 'checkpoint': 'best', 'imgsz': 640, 'command': command,
              'data': str(DATA), 'weights': str(weights), 'weights_sha256': digest(weights),
              'overall': overall, 'defect_macro': defect, 'per_class': per_class,
              'capture': capture, 'speed_ms': result.speed, 'save_dir': str(result.save_dir),
              'GPU': torch.cuda.get_device_name(0), 'half': False,
              'parameters': int(ns['n_p']), 'GFLOPs': float(ns['flops'])}
    write_json(run / f'best-{split}.json', record)
    write_json(Path(result.save_dir) / 'metrics.json', record)
    write_csv(run / f'best-{split}.csv', [{'experiment': exp + '-local', 'split': split,
               'scope': 'overall', **overall}, {'experiment': exp + '-local', 'split': split,
               'scope': 'defect_macro', **defect}])
    write_csv(run / f'best-{split}-per-class.csv', per_class)


def update_report(state):
    FIGURES.mkdir(parents=True, exist_ok=True)
    lines = ['# EPRI_v11_mirror4_no_good 方法1本机实验', '',
             f'更新时间：{now()}；队列状态：`{state["status"]}`。', '',
             '数据：broken / flash / string；train 1200、val(valid) 100、test 88 张。', '',
             '五组均在本机 RTX 2060 6GB 从零训练；batch=4、workers=1、220 epochs、imgsz=640、'
             'AdamW、lr0=1e-4、weight_decay=1e-4、seed=0、AMP off、patience=0；其余参数遵循 train.py --formal。', '',
             '顺序：M1-000 → M1-111 → M1-100 → M1-010 → M1-001。'
             'val 用于选择 best.pt；最终 test 使用同组 best.pt、相同数据配置和输入尺寸。'
             '表中数值为独立重评 best.pt 的结果，val 与 test 分开。', '',
             '显示名均有 -local 后缀；算法增益只相对本机同配置 M1-000-local 基线计算。'
             '本数据集尚无已纳入的服务器实验。', '',
             '| 实验 | 状态 | 运行位置 | batch |', '|---|---|---|---|']
    for job in state['jobs']:
        lines.append(f'| {job["id"]}-local | {job["status"]} | 本机 | 4 |')
    for split in ['val', 'test']:
        records = [json.loads((run_dir(exp) / f'best-{split}.json').read_text())
                   for exp, _ in EXPERIMENTS if (run_dir(exp) / f'best-{split}.json').exists()]
        baseline = next((r for r in records if r['experiment'] == 'M1-000-local'), None)
        rows = []
        lines += ['', f'## {split}（' + ('选权重依据' if split == 'val' else '最终评价') + '）', '']
        if not records:
            lines.append('等待训练正常结束后评价；无可报告结果。')
            continue
        lines += ['| 实验 | P | R | F1 | mAP50 | mAP75 | mAP50-95 | ΔmAP50-95 (pp) |',
                  '|---|---|---|---|---|---|---|---|']
        for r in records:
            gain = 100 * (r['overall']['mAP50-95'] - baseline['overall']['mAP50-95']) if baseline else None
            row = {k: r[k] for k in ['experiment', 'location', 'training_batch', 'checkpoint', 'split']}
            row.update(r['overall'], defect_mAP50=r['defect_macro']['mAP50'],
                       defect_mAP50_95=r['defect_macro']['mAP50-95'], gain_mAP50_95_pp=gain)
            rows.append(row)
            cells = ' | '.join(f'{r["overall"][k]:.4f}' for k in METRICS)
            lines.append(f'| {r["experiment"]} | {cells} | {gain:+.2f} |')
        write_csv(FIGURES / f'overall-{split}.csv', rows)
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(9, 4))
        ax.bar([r['experiment'] for r in records], [r['overall']['mAP50-95'] for r in records])
        ax.set(ylabel='mAP50-95', ylim=(0, 1), title=f'EPRI no-good / best.pt / {split} / local batch=4')
        fig.tight_layout()
        fig.savefig(FIGURES / f'comparison-{split}.png', dpi=160)
        plt.close(fig)
        lines += ['', f'![{split} comparison](../assets/epri-no-good-method1-local/comparison-{split}.png)']
    lines += ['', '## 复现与归档', '',
              '- 队列命令、各阶段命令、日志、状态与数据检查：`runs/logs/epri-no-good-method1-local-20261210/`。',
              '- 每组 CSV、args.yaml、原生曲线、独立 val/test JSON/CSV：`runs/train/<实验名>/`。',
              '- test/val 混淆矩阵、PR/F1 曲线、paper_data.txt：`runs/val/<实验名>-best-<split>/`。',
              '- 按本次明确要求，不进行每20轮检查点或指标归档；保留完整原生 results.csv。',
              '- 训练正常结束后 best.pt、last.pt 复制到 `weights/EPRI_v11_mirror4_no_good/<实验名>/`，'
              'SHA256 核验记录在各组 `archive.json`。', '']
    REPORT.write_text('\n'.join(lines))


def queue(dry_run=False, continue_queue=False):
    import yaml
    cfg = yaml.safe_load(DATA.read_text())
    if cfg['nc'] != 3 or cfg['names'] != ['broken', 'flash', 'string']:
        raise RuntimeError('数据配置与三分类方案不一致')
    jobs = []
    for exp, filename in EXPERIMENTS:
        model = yaml.safe_load((CONFIG / 'models' / filename).read_text())
        original = yaml.safe_load((ROOT / 'configs/experiments/method1-epri/models' / filename).read_text())
        original['nc'] = 3
        if original != model:
            raise RuntimeError(f'{exp}: 除 nc 外网络结构发生变化')
        if run_dir(exp).exists() and not continue_queue:
            raise FileExistsError(run_dir(exp))
        command = [sys.executable, '-u', str(Path(__file__).resolve()), '--stage', 'train', '--experiment', exp]
        jobs.append({'id': exp, 'status': 'pending', 'output': str(run_dir(exp)),
                     'command': command, 'stages': []})
        print(shlex.join(command), flush=True)
    if dry_run:
        return
    # 在短命子进程检查 CUDA，队列父进程不占用显存。
    gpu = json.loads(subprocess.check_output([sys.executable, '-c',
        "import json, torch; assert torch.cuda.is_available(); "
        "torch.zeros(1, device='cuda').sum().item(); "
        "print(json.dumps({'name': torch.cuda.get_device_name(0)}))"], text=True))
    QUEUE.mkdir(parents=True, exist_ok=True)
    status = QUEUE / 'status.json'
    if status.exists() and not continue_queue:
        raise FileExistsError(status)
    lock = (ROOT / 'runs/local-series.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    inventory = {}
    from ultralytics.data.utils import check_det_dataset
    resolved = check_det_dataset(str(DATA), autodownload=False)
    for split, expected in [('train', 1200), ('val', 100), ('test', 88)]:
        image_dir = Path(resolved[split])
        support = [0, 0, 0]
        images = [p for p in image_dir.iterdir() if p.suffix.lower() in ['.jpg', '.jpeg', '.png', '.bmp']]
        if len(images) != expected:
            raise RuntimeError(f'{split}: expected {expected} images, got {len(images)}')
        for image in images:
            label = image_dir.parent / 'labels' / f'{image.stem}.txt'
            for line in label.read_text().splitlines():
                values = [float(v) for v in line.split()]
                if len(values) != 5 or values[0] not in [0, 1, 2] or not all(0 <= v <= 1 for v in values[1:]):
                    raise RuntimeError(f'Invalid label {label}: {line}')
                support[int(values[0])] += 1
        inventory[split] = {'images': len(images), 'support': support}
    write_json(QUEUE / 'dataset-inventory.json', inventory)
    sources = [Path(__file__).resolve(), ROOT / 'train.py', ROOT / 'val.py', DATA]
    sources += [CONFIG / 'models' / filename for _, filename in EXPERIMENTS]
    state = {'status': 'running', 'pid': os.getpid(), 'started_at': now(), 'jobs': jobs,
             'data': str(DATA), 'epochs': 220, 'imgsz': 640, 'batch': 4, 'workers': 1,
             'amp': False, 'seed': 0, 'GPU': gpu['name'],
             'source_sha256': {str(p.relative_to(ROOT)): digest(p) for p in sources}}
    if continue_queue:
        previous = json.loads(status.read_text())
        if previous['status'] != 'interrupted':
            raise RuntimeError(f'只能继续已中断的队列: {previous["status"]}')
        old_jobs = {j['id']: j for j in previous['jobs']}
        for job in jobs:
            old = old_jobs[job['id']]
            job['stages'] = old['stages']
            if old['status'] == 'completed':
                job.update(old)
                continue
            for stage in job['stages']:
                if stage['status'] == 'running':
                    stage.update(status='interrupted', ended_at=previous['ended_at'])
            if Path(job['output']).exists():
                checkpoint = Path(job['output']) / 'weights/last.pt'
                if not checkpoint.is_file():
                    raise RuntimeError(f'已有输出但无可续训检查点: {checkpoint}')
                job['command'] += ['--resume', str(checkpoint)]
                job['resume_checkpoint'] = str(checkpoint)
        state['restart_history'] = previous.get('restart_history', []) + [{
            'previous_pid': previous['pid'], 'previous_started_at': previous['started_at'],
            'interrupted_at': previous['ended_at'], 'previous_source_sha256': previous['source_sha256'],
            'reason': '用户改顺序为000/111/100/010/001，并取消本次每20轮归档'}]
    state['milestone_archiving'] = False
    child = None
    env = os.environ.copy()
    env.update(OMP_NUM_THREADS='4', PYTHONUNBUFFERED='1', TZ='Asia/Shanghai', WANDB_MODE='disabled')

    def save():
        write_json(status, state)

    def stop(sig, _):
        if child is not None and child.poll() is None:
            os.killpg(child.pid, signal.SIGTERM)
        state.update(status='interrupted', ended_at=now())
        save()
        raise SystemExit(128 + sig)

    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    save()
    update_report(state)
    try:
        for job in jobs:
            if job['status'] == 'completed':
                continue
            job.update(status='running', started_at=now())
            save()
            update_report(state)
            for label in ['train', 'val', 'test']:
                command = job['command'] if label == 'train' else [sys.executable, '-u', str(Path(__file__).resolve()),
                           '--stage', 'evaluate', '--experiment', job['id'], '--split', label]
                log = QUEUE / f'{job["id"]}-{label}.log'
                stage = {'label': label, 'command': command, 'log': str(log),
                         'status': 'running', 'started_at': now()}
                job['stages'].append(stage)
                print(now(), 'START', job['id'], label, flush=True)
                with log.open('ab' if label == 'train' and job.get('resume_checkpoint') else 'xb') as stream:
                    child = subprocess.Popen(command, cwd=ROOT, env=env, stdin=subprocess.DEVNULL,
                                             stdout=stream, stderr=subprocess.STDOUT, start_new_session=True)
                    stage['pid'] = child.pid
                    save()
                    code = child.wait()
                stage.update(status='completed' if code == 0 else 'failed', returncode=code, ended_at=now())
                save()
                if code:
                    raise RuntimeError(f'{job["id"]} {label} failed (exit={code}), see {log}')
                if label == 'train':
                    run = Path(job['output'])
                    with (run / 'results.csv').open() as stream:
                        rows = [{k.strip(): v.strip() for k, v in r.items()} for r in csv.DictReader(stream)]
                    if [int(r['epoch']) for r in rows] != list(range(1, 221)):
                        raise RuntimeError('训练未完整完成 220 轮')
                    records = [archive_file(run / f'weights/{ck}.pt', ARCHIVE / run.name / f'{ck}.pt')
                               for ck in ['best', 'last']]
                    write_json(run / 'archive.json', {'weights': records, 'milestone_archiving': False})
                update_report(state)
            job.update(status='completed', ended_at=now())
            save()
            update_report(state)
        state.update(status='completed', ended_at=now())
    except Exception as error:
        state.update(status='failed', error=str(error), ended_at=now())
        for job in jobs:
            if job['status'] == 'running':
                job.update(status='failed', error=str(error), ended_at=now())
        raise
    finally:
        save()
        update_report(state)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage', choices=['queue', 'train', 'evaluate'], default='queue')
    parser.add_argument('--experiment', choices=[e for e, _ in EXPERIMENTS])
    parser.add_argument('--split', choices=['val', 'test'])
    parser.add_argument('--dry-run', action='store_true')
    parser.add_argument('--continue-queue', action='store_true')
    parser.add_argument('--resume', type=Path)
    args = parser.parse_args()
    if args.stage != 'queue' and args.experiment is None:
        parser.error('--experiment is required for train/evaluate')
    if args.stage == 'evaluate' and args.split is None:
        parser.error('--split is required for evaluate')
    if args.stage == 'train':
        train(args.experiment, args.resume)
    elif args.stage == 'evaluate':
        evaluate(args.experiment, args.split)
    else:
        queue(args.dry_run, args.continue_queue)
