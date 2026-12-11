#!/usr/bin/env python
"""只读分析已完成的 EPRI no-good 实验；导出阶段对比及曲线，不占用训练 GPU。"""
import csv
import hashlib
import json
import math
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import yaml
from epri_result_tables import collect, gain

ROOT = Path(__file__).resolve().parents[1]
QUEUE = ROOT / 'runs/logs/epri-no-good-method1-local-20261210'
OUT = ROOT / 'runs/train/EPRI_v11_mirror4_no_good-analysis-local'
FIG = ROOT / 'docs/assets/epri-no-good-method1-local/stage-analysis'
KEYS = ['P', 'R', 'F1', 'mAP50', 'mAP75', 'mAP50-95']


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def write_csv(name, rows):
    if not rows:
        return
    with (OUT / name).open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    FIG.mkdir(parents=True, exist_ok=True)
    state = json.loads((QUEUE / 'status.json').read_text())
    records, verified, arguments = [], [], []
    for job in state['jobs']:
        if job['status'] != 'completed':
            continue
        run = Path(job['output'])
        args = yaml.safe_load((run / 'args.yaml').read_text())
        comparable = {k: v for k, v in args.items()
                      if k not in ['model', 'name', 'save_dir', 'resume', 'nbs']}
        if arguments and comparable != arguments[0]:
            raise RuntimeError(f'训练参数不一致: {job["id"]}')
        arguments.append(comparable)
        with (run / 'results.csv').open() as stream:
            history = [{k.strip(): float(v) for k, v in row.items()} for row in csv.DictReader(stream)]
        if [r['epoch'] for r in history] != list(range(1, 221)):
            raise RuntimeError(f'{job["id"]}: epochs not 1..220')
        if not all(math.isfinite(v) for r in history for v in r.values()):
            raise RuntimeError(f'{job["id"]}: non-finite history')
        best = max(history, key=lambda r: .1 * r['metrics/mAP50(B)'] + .9 * r['metrics/mAP50-95(B)'])
        data = {split: json.loads((run / f'best-{split}.json').read_text()) for split in ['val', 'test']}
        archive = json.loads((run / 'archive.json').read_text())
        for checkpoint in archive['weights']:
            for key in ['source', 'archive']:
                if sha256(checkpoint[key]) != checkpoint['sha256']:
                    raise RuntimeError(f'SHA256 mismatch: {checkpoint[key]}')
            verified.append({'experiment': job['id'] + '-local', **checkpoint, 'verified_now': True})
        best_hash = next(r['sha256'] for r in archive['weights'] if Path(r['source']).name == 'best.pt')
        for split, expected in [('val', {'images': 100, 'support': [70, 204, 125]}),
                                ('test', {'images': 88, 'support': [69, 95, 109]})]:
            if data[split]['weights_sha256'] != best_hash or data[split]['capture'] != expected:
                raise RuntimeError('评价权重或数据集不一致')
        if abs(best['metrics/mAP50-95(B)'] - data['val']['overall']['mAP50-95']) > 1e-5:
            raise RuntimeError('最佳轮次与 val 重评不一致')
        seconds = sum((datetime.fromisoformat(stage['ended_at']) - datetime.fromisoformat(stage['started_at'])).total_seconds()
                      for stage in job['stages'] if stage['label'] == 'train')
        records.append({'experiment': job['id'] + '-local', 'id': job['id'], 'history': history,
                        'best_epoch': int(best['epoch']), 'train_hours': seconds / 3600,
                        'tail30_val_mAP50_95': float(np.mean([r['metrics/mAP50-95(B)'] for r in history[-30:]])),
                        'last_val_mAP50_95': history[-1]['metrics/mAP50-95(B)'], **data})
    baseline = next(r for r in records if r['id'] == 'M1-000')
    epochs = {r['experiment']: r['best_epoch'] for r in records}
    evaluations = {split: [r for r in collect(state, split) if r['experiment'] in epochs]
                   for split in ['val', 'test']}
    for split in ['val', 'test']:
        overall, per_class = [], []
        for d in evaluations[split]:
            common = {'experiment': d['experiment'], 'location': '本机', 'training_batch': 4,
                      'split': split, 'checkpoint': d['checkpoint'], 'best_epoch': epochs[d['experiment']],
                      'completed_epoch': d['completed_epoch']}
            for scope in ['overall', 'defect_macro']:
                overall.append({**common, 'scope': scope, **d[scope],
                                **{'delta_' + k + '_pp': gain(d, evaluations[split], scope, k) for k in KEYS}})
            matching_baseline = next((r for r in evaluations[split] if r['experiment'] == 'M1-000-local'
                                      and r['checkpoint'] == d['checkpoint']), None)
            for c in d['per_class']:
                b = next((r for r in matching_baseline['per_class'] if r['class'] == c['class']), None) if matching_baseline else None
                per_class.append({**common, **c,
                                  **{'delta_' + k + '_pp': 100 * (c[k] - b[k]) if b else None for k in KEYS}})
        write_csv(f'overall-{split}.csv', overall)
        write_csv(f'per-class-{split}.csv', per_class)
    efficiency = []
    convergence = []
    for r in records:
        d, b = r['test'], baseline['test']
        efficiency.append({'experiment': r['experiment'], 'location': '本机', 'training_batch': 4,
                           'parameters_fused': d['parameters'], 'GFLOPs_640': d['GFLOPs'],
                           'parameters_change_percent': 100 * (d['parameters'] / b['parameters'] - 1),
                           'GFLOPs_change_percent': 100 * (d['GFLOPs'] / b['GFLOPs'] - 1),
                           'train_hours': r['train_hours'], 'test_inference_ms_per_image': d['speed_ms']['inference']})
        convergence.append({'experiment': r['experiment'], 'best_epoch': r['best_epoch'],
                            'best_val_mAP50_95': r['val']['overall']['mAP50-95'],
                            'last_val_mAP50_95': r['last_val_mAP50_95'],
                            'tail30_val_mAP50_95': r['tail30_val_mAP50_95'],
                            'val_test_gap_pp': 100 * (r['val']['overall']['mAP50-95'] - d['overall']['mAP50-95'])})
    write_csv('efficiency.csv', efficiency)
    write_csv('convergence.csv', convergence)
    write_csv('archive-verification.csv', verified)

    colors = ['#337ab7', '#d55e00', '#009e73', '#8064a2', '#b89e00']
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    series = [('metrics/mAP50-95(B)', 'Validation mAP50-95 (weight selection)', 100),
              ('train/giou_loss', 'Training GIoU loss', 1),
              ('val/giou_loss', 'Validation GIoU loss', 1),
              ('val/cls_loss', 'Validation classification loss', 1)]
    for ax, (key, title, scale) in zip(axes.flat, series):
        for color, r in zip(colors, records):
            x = np.arange(1, 221)
            y = np.asarray([row[key] for row in r['history']]) * scale
            ax.plot(x, y, color=color, alpha=.16, lw=.7)
            rolling = np.asarray([y[max(0, i-9):i+1].mean() for i in range(len(y))])
            ax.plot(x, rolling, color=color, label=r['experiment'], lw=1.6)
            if key == 'metrics/mAP50-95(B)':
                ax.scatter(r['best_epoch'], r['val']['overall']['mAP50-95'] * 100, color=color, s=28)
        ax.set(title=title, xlabel='Completed epoch')
        ax.grid(alpha=.2)
        if scale == 100:
            ax.set_ylabel('%')
            ax.legend(fontsize=8)
    fig.suptitle('EPRI no-good / local batch=4 / raw + trailing 10-epoch mean')
    fig.tight_layout()
    fig.savefig(FIG / 'training-curves.png', dpi=170)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for ax, split in zip(axes, ['val', 'test']):
        compared = evaluations[split]
        x = np.arange(len(compared))
        for i, key in enumerate(['mAP50', 'mAP50-95']):
            values = [r['overall'][key] * 100 for r in compared]
            bars = ax.bar(x + (i-.5)*.34, values, .34, label=key, color=['#337ab7', '#009e73'][i])
            ax.bar_label(bars, fmt='%.2f', fontsize=8, padding=2)
        ax.set_xticks(x, [r['experiment']+'\n'+r['checkpoint']+f' / epoch {r["completed_epoch"]}' for r in compared], fontsize=8)
        ax.set(ylim=(0, 100), ylabel='%', title=f'{split}: best + evaluated last.pt')
        ax.legend()
    fig.tight_layout()
    fig.savefig(FIG / 'val-test-comparison.png', dpi=170)
    plt.close(fig)

    improvements = [r for r in records if r['id'] != 'M1-000']
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for ax, key in zip(axes, ['mAP50', 'mAP50-95']):
        x = np.arange(3)
        width = .8 / len(improvements)
        for i, r in enumerate(improvements):
            values = [100 * (c[key] - b[key]) for c, b in zip(r['test']['per_class'], baseline['test']['per_class'])]
            bars = ax.bar(x + (i-(len(improvements)-1)/2)*width, values, width,
                          label=r['experiment'], color=colors[i+1])
            ax.bar_label(bars, fmt='%+.2f', fontsize=8, padding=3)
        ax.axhline(0, color='black', lw=.8)
        ax.set_xticks(x, ['broken', 'flash', 'string'])
        ax.set(title=f'Test {key}: delta vs M1-000-local', ylabel='Percentage points')
        ax.margins(y=.3)
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG / 'test-per-class-gains.png', dpi=170)
    plt.close(fig)
    summary = {'generated_at': datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(timespec='seconds'),
               'completed_experiments': [r['experiment'] for r in records],
               'queue_snapshot': [{'id': j['id'], 'status': j['status']} for j in state['jobs']],
               'records': [{k: v for k, v in r.items() if k != 'history'} for r in records],
               'evaluations': evaluations,
               'archive_verification': verified,
               'comparison_notes': ['nbs normalized to batch_size in trainer.py before optimization',
                                    '000 resumed after epoch1 to change queue and checkpoint policy',
                                    'single seed; test is not used to choose epochs',
                                    'no milestone archiving, explicitly waived by user']}
    (OUT / 'summary.json').write_text(json.dumps(summary, indent=2, ensure_ascii=False) + '\n')
    (OUT / 'common-args.yaml').write_text(yaml.safe_dump(arguments[0], sort_keys=False, allow_unicode=True))
    print('Completed:', summary['completed_experiments'])
    print('Verified best/last source and archive SHA256:', len(verified), 'checkpoints')
    print('CSV:', OUT)
    print('Figures:', FIG)


if __name__ == '__main__':
    main()
