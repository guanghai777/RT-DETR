#!/usr/bin/env python
"""Wait for a local M2 queue, preflight S4/S5, train once, and publish local tables.

No GPU is touched until the predecessor has completed training, val/test and
archiving and released the shared local-series lock. Any failed stage stops.
"""
import argparse
import csv
import fcntl
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
import traceback

from run_method2_local_series import (ROOT, load_manifest, now, resolve_root_path,
                                      save_json, sha256_file)

METRICS = ('Precision', 'Recall', 'F1', 'mAP50', 'mAP75', 'mAP50-95')
CLASSES = ('insulator', 'broken_disc', 'Glass_Loss', 'pollution-flashover')


def parse_paper(path):
    rows = [[v.strip() for v in line.strip().strip('|').split('|')]
            for line in path.read_text().splitlines() if line.startswith('|')]
    info = next(row for row in rows if len(row) == 8 and row[0].replace('.', '', 1).isdigit())
    parsed = {}
    for row in rows:
        if len(row) == 7 and row[0] in (*CLASSES, 'all(平均数据)', 'defect(宏平均)'):
            parsed[row[0]] = dict(zip(METRICS, map(float, row[1:])))
    if set(parsed) != {*CLASSES, 'all(平均数据)', 'defect(宏平均)'}:
        raise RuntimeError(f'Incomplete metrics in {path}')
    return parsed, dict(GFLOPs=float(info[0]), Params=int(info[1].replace(',', '')),
                        FPS=float(info[6]), FPS_full=float(info[5]))


def table(rows, fields):
    return '\n'.join(['| ' + ' | '.join(fields) + ' |',
                      '|' + '|'.join(['---'] * len(fields)) + '|'] +
                     ['| ' + ' | '.join(str(row[f]) for f in fields) + ' |' for row in rows])


def generate_report(status_path, report_path, asset_dir):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    queue = json.loads(status_path.read_text())
    if queue['state'] != 'completed' or [e['id'] for e in queue['experiments']] != ['M2-S4', 'M2-S5']:
        raise RuntimeError('Both S4/S5 must complete before generating final tables')
    asset_dir.mkdir(parents=True, exist_ok=False)
    records = []
    for exp in queue['experiments']:
        archive = json.loads(resolve_root_path(exp['archive']).read_text())
        weights = archive['weights']
        for record in [weights['best'], weights['last'], *weights['milestones'].values()]:
            if sha256_file(resolve_root_path(record['path'])) != record['sha256']:
                raise RuntimeError(f"SHA256 mismatch: {record['path']}")
        train_stage = next(s for s in exp['stages'] if s['label'] == 'train')
        from datetime import datetime
        hours = (datetime.fromisoformat(train_stage['ended_at']) -
                 datetime.fromisoformat(train_stage['started_at'])).total_seconds() / 3600
        for split in ('val', 'test'):
            directory = resolve_root_path(exp[f'{split}_dir'])
            metrics, info = parse_paper(directory / 'paper_data.txt')
            records.append(dict(id=exp['id'], split=split, metrics=metrics, info=info,
                                directory=directory, train_hours=hours, archive=exp['archive'],
                                train_log=train_stage['log']))
    lines = ['<!-- m2-s4-s5-results:start -->', '## 16 方法二 S4/S5 本机正式实验', '',
             f"队列完成时间：{queue['completed_at']}；Git HEAD：`{queue['git_commit']}`。",
             f"本机 RTX 2060，batch={queue['batch']}，workers={queue['workers']}，"
             f"epochs={queue['epochs']}，imgsz=640，seed=0，AdamW，AMP=False，deterministic=True，YAML随机初始化。",
             'best.pt 由 val 选择；test 为最终评价。总体及缺陷 F1 均为逐类 F1 的宏平均。',
             '精度表为 0–1；FLOPs 单位 GFLOPs@640，FPS 来自 val.py（推理及全流程分别列出）。',
             '指标读取原始 paper_data.txt，保留其四位小数精度；阶段权重及 best/last 的归档 SHA256 已重新核验。', '']
    for split in ('val', 'test'):
        selected = [r for r in records if r['split'] == split]
        lines += [f'### {split} 总体与缺陷宏平均', '']
        overall = [dict(Experiment=r['id'] + '-local', Location='local', Batch=queue['batch'],
                        Scope=scope, **r['metrics'][key])
                   for r in selected for scope, key in [('overall', 'all(平均数据)'), ('defect_macro', 'defect(宏平均)')]]
        per_class = [dict(Experiment=r['id'] + '-local', Location='local', Batch=queue['batch'],
                          Class=name, **r['metrics'][name]) for r in selected for name in CLASSES]
        for filename, values in [(f'{split}-overall.csv', overall), (f'{split}-per-class.csv', per_class)]:
            with (asset_dir / filename).open('x', newline='') as stream:
                writer = csv.DictWriter(stream, fieldnames=list(values[0]))
                writer.writeheader()
                writer.writerows(values)
        lines += [table(overall, list(overall[0])), '', f'### {split} 四类明细', '',
                  table(per_class, list(per_class[0])), '']
        for name in ('PR_curve', 'F1_curve', 'confusion_matrix', 'confusion_matrix_normalized'):
            fig, axes = plt.subplots(1, 2, figsize=(18, 8))
            for ax, record in zip(axes, selected):
                source = record['directory'] / f'{name}.png'
                ax.imshow(plt.imread(source))
                ax.set_title(record['id'] + '-local / ' + split)
                ax.axis('off')
            fig.tight_layout()
            output = asset_dir / f'{split}-{name}-comparison.png'
            fig.savefig(output, dpi=160)
            plt.close(fig)
            link = os.path.relpath(output, report_path.parent)
            lines += [f'![{split} {name}]({link})', '']
    efficiency = [dict(Experiment=r['id'] + '-local', **r['info'], Train_hours=round(r['train_hours'], 3))
                  for r in records if r['split'] == 'test']
    lines += ['### 参数量、计算量、速度与训练耗时', '', table(efficiency, list(efficiency[0])), '']
    fig, axes = plt.subplots(1, 2, figsize=(9, 4))
    for ax, key, scale in zip(axes, ('Params', 'GFLOPs'), (1e6, 1)):
        ax.bar([r['Experiment'] for r in efficiency], [r[key] / scale for r in efficiency])
        ax.set_ylabel('Parameters (M)' if key == 'Params' else 'GFLOPs @640')
    fig.tight_layout()
    output = asset_dir / 'complexity-comparison.png'
    fig.savefig(output, dpi=160)
    plt.close(fig)
    lines += [f'![复杂度对比]({os.path.relpath(output, report_path.parent)})', '', '### 综合比较', '']
    # Describe each tradeoff without choosing a winner from test or mAP50 alone.
    test = [r for r in records if r['split'] == 'test']
    for scope, key in [('总体', 'all(平均数据)'), ('缺陷宏平均', 'defect(宏平均)'), *[(n, n) for n in CLASSES[1:]]]:
        a, b = test[0]['metrics'][key], test[1]['metrics'][key]
        deltas = '，'.join(f'{m} {100 * (b[m] - a[m]):+.2f} pp' for m in METRICS)
        lines.append(f'- test {scope}，S5 相对 S4：{deltas}。')
    lines += ['', '上表同时给出误检（Precision）、漏检（Recall）、F1、各缺陷类 AP 与计算成本；'
              '存在指标取舍时不按 mAP50 单独判优。test 仅报告最终结果，不用于重选权重或调参。', '',
              '### 产物与追溯', '', f'- 完整队列状态：`{status_path}`']
    for r in test:
        lines += [f"- {r['id']}：训练日志 `{r['train_log']}`；权重及 SHA256 `{r['archive']}`。"]
    lines += ['<!-- m2-s4-s5-results:end -->', '']
    text = report_path.read_text()
    if '<!-- m2-s4-s5-results:start -->' in text:
        raise FileExistsError('S4/S5 report section already exists; refusing to overwrite')
    temporary = report_path.with_suffix('.md.tmp')
    temporary.write_text(text.rstrip() + '\n\n' + '\n'.join(lines))
    temporary.replace(report_path)
    save_json(asset_dir / 'summary.json', dict(queue=str(status_path), records=[
        {k: str(v) if isinstance(v, Path) else v for k, v in r.items()} for r in records]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--after-status', required=True)
    parser.add_argument('--config', required=True)
    parser.add_argument('--log-root', required=True)
    parser.add_argument('--preflight-json', default='runs/local-check/method2-s4-s5-b4.json')
    parser.add_argument('--batch', type=int, default=4)
    parser.add_argument('--workers', type=int, default=1)
    parser.add_argument('--device', default='0')
    args = parser.parse_args()
    predecessor = resolve_root_path(args.after_status)
    manifest = load_manifest(args.config)
    if manifest['experiment_order'] != ['M2-S4', 'M2-S5']:
        raise RuntimeError('Followup is only authorized for S4/S5')
    log_root = resolve_root_path(args.log_root)
    if not log_root.is_relative_to((ROOT / 'runs/logs').resolve()):
        raise RuntimeError('--log-root must be under runs/logs')
    log_root.mkdir(parents=True, exist_ok=True)
    path = log_root / 'followup-status.json'
    if path.exists():
        raise FileExistsError(path)
    # One followup per checkout; shared series lock additionally excludes training.
    lock = (ROOT / 'runs/method2-followup.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    source_paths = [Path(__file__), ROOT / 'scripts/run_method2_local_series.py',
                    ROOT / 'scripts/check_method2_models.py', ROOT / 'train.py', ROOT / 'val.py',
                    ROOT / 'ultralytics/nn/tasks.py', ROOT / 'ultralytics/nn/extra_modules/block.py',
                    ROOT / 'ultralytics/nn/extra_modules/transformer.py', ROOT / 'ultralytics/engine/trainer.py',
                    manifest['config_path'], manifest['data_yaml'], *manifest['models'].values(),
                    ROOT / 'configs/experiments/method1-epri-no-good/models/M1-111-full.yaml']
    fingerprints = {str(p.resolve()): sha256_file(p) for p in source_paths}
    status = dict(git_commit=subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip(),
                  source_sha256=fingerprints,
                  environment={k: os.environ.get(k) for k in ('LD_LIBRARY_PATH', 'OMP_NUM_THREADS', 'TZ')},
                  state='waiting_predecessor', pid=os.getpid(), started_at=now(),
                  cwd=str(ROOT), python=sys.executable, command=[sys.executable, *sys.argv],
                  after_status=str(predecessor), epochs=manifest['training']['epochs'], stages=[])
    child = None

    def persist():
        save_json(path, status)

    def stop(signum, _frame):
        if child is not None and child.poll() is None:
            os.killpg(child.pid, signal.SIGTERM)
        status.update(state='interrupted', ended_at=now())
        for stage in status['stages']:
            if stage['state'] == 'running':
                stage.update(state='interrupted', ended_at=now(), returncode=None)
        persist()
        raise SystemExit(128 + signum)

    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    persist()

    def execute(label, command):
        nonlocal child
        log = log_root / f'{label}.log'
        stage = dict(label=label, state='running', command=command, cwd=str(ROOT),
                     python=sys.executable, started_at=now(), log=str(log))
        status.update(state=label)
        status['stages'].append(stage)
        persist()
        with log.open('x') as stream:
            child = subprocess.Popen(command, cwd=ROOT, stdin=subprocess.DEVNULL,
                                     stdout=stream, stderr=subprocess.STDOUT, start_new_session=True)
            stage['pid'] = child.pid
            persist()
            code = child.wait()
        child = None
        stage.update(state='completed' if code == 0 else 'failed', returncode=code, ended_at=now())
        persist()
        if code:
            raise subprocess.CalledProcessError(code, command)

    try:
        while True:
            data = json.loads(predecessor.read_text())
            state = data.get('state')
            if state in ('failed', 'interrupted'):
                raise RuntimeError(f'Predecessor queue {state}; S4/S5 will not run')
            if state == 'completed':
                experiments = data.get('experiments', [])
                if (not experiments or experiments[-1]['id'] != 'M2-S3' or
                        any(e['state'] != 'completed' for e in experiments)):
                    raise RuntimeError('Predecessor does not show all S1/S2/S3 completed')
                for exp in experiments:
                    if any(s.get('returncode') != 0 for s in exp['stages']):
                        raise RuntimeError('Predecessor has a stage without successful exit code')
                with (ROOT / 'runs/local-series.lock').open('a') as series_lock:
                    try:
                        fcntl.flock(series_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    except BlockingIOError:
                        time.sleep(30)
                        continue
                break
            pid = int(data['pid'])
            cmdline = Path(f'/proc/{pid}/cmdline')
            if not cmdline.exists() or b'run_method2_local_series.py' not in cmdline.read_bytes():
                raise RuntimeError('Predecessor exited without completed status; preserving its state')
            time.sleep(30)
        for source, digest in fingerprints.items():
            if sha256_file(source) != digest:
                raise RuntimeError(f'Source changed while waiting: {source}')
        # Refuse to share the GPU with a newly started compute job.
        output = subprocess.check_output(['nvidia-smi', '--query-compute-apps=pid', '--format=csv,noheader'], text=True)
        if output.strip():
            raise RuntimeError(f'GPU has compute processes after predecessor: {output.strip()}')
        preflight = resolve_root_path(args.preflight_json)
        if preflight.exists():
            raise FileExistsError(f'Refusing to replace preflight report: {preflight}')
        common = ['--config', str(manifest['config_path']), '--batch', str(args.batch), '--device', args.device]
        execute('preflight', [sys.executable, '-u', 'scripts/check_method2_models.py', *common,
                              '--json-out', str(preflight)])
        execute('dry-run', [sys.executable, '-u', 'scripts/run_method2_local_series.py', *common,
                           '--workers', str(args.workers), '--dry-run'])
        series = log_root / 'series'
        execute('series', [sys.executable, '-u', 'scripts/run_method2_local_series.py', *common,
                          '--workers', str(args.workers), '--skip-preflight',
                          '--preflight-json', str(preflight), '--log-root', str(series)])
        status.update(state='reporting')
        persist()
        report = ROOT / 'docs/reports/insulator-4cls-ng-combined.md'
        assets = ROOT / 'docs/assets/insulator-4cls-no-glassdirty/method2-s4-s5'
        stage = dict(label='report', state='running', started_at=now(),
                     report=str(report), assets=str(assets))
        status['stages'].append(stage)
        persist()
        generate_report(series / 'status.json', report, assets)
        stage.update(state='completed', ended_at=now(), returncode=0)
        status.update(state='completed', ended_at=now(), report=str(report))
        persist()
    except BaseException as exc:
        if status['state'] != 'interrupted':
            for stage in status['stages']:
                if stage['state'] == 'running':
                    stage.update(state='failed', ended_at=now(), returncode=getattr(exc, 'returncode', None))
            status.update(state='failed', error=f'{type(exc).__name__}: {exc}', ended_at=now())
            persist()
        traceback.print_exc()
        raise


if __name__ == '__main__':
    main()
