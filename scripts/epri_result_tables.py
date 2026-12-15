"""将已评价的 best/last 并入同一 split 的结果表；纯文件处理，不接触训练进程。"""
import argparse
import csv
import fcntl
import json
import re
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
QUEUE = ROOT / 'runs/logs/epri-no-good-method1-local-20261210'
REPORT = ROOT / 'docs/reports/method1-epri-no-good-analysis.md'
FIGURES = ROOT / 'docs/assets/epri-no-good-method1-local'
SERVER_SUMMARY = ROOT / 'runs/train/EPRI_v11_mirror4_no_good-server-baseline-analysis-20261213/summary.json'
METRICS = ['P', 'R', 'F1', 'mAP50', 'mAP75', 'mAP50-95']


def collect(state, split):
    records = []
    for job in state['jobs']:
        run = Path(job['output'])
        for checkpoint in ['best', 'last']:
            path = run / f'{checkpoint}-{split}.json'
            if not path.exists():
                continue
            record = json.loads(path.read_text())
            if 'completed_epoch' not in record:
                with (run / 'results.csv').open() as stream:
                    history = [{k.strip(): float(v) for k, v in row.items()} for row in csv.DictReader(stream)]
                selected = (history[-1] if checkpoint == 'last' else
                            max(history, key=lambda r: .1*r['metrics/mAP50(B)']+.9*r['metrics/mAP50-95(B)']))
                record['completed_epoch'] = int(selected['epoch'])
            records.append(record)
    return records


def reference(record, records):
    name = 'M1-000-server' if record['experiment'] == 'M1-000-server' else 'M1-000-local'
    return next((r for r in records if r['experiment'] == name
                 and r['training_batch'] == record['training_batch']
                 and r['checkpoint'] == record['checkpoint']), None)


def gain(record, records, scope='overall', key='mAP50-95'):
    baseline = reference(record, records)
    if baseline is None:
        return None
    return 100 * (record[scope][key] - baseline[scope][key])


def metric_table(records, scope='overall', percent=True, preserved_rows=()):
    lines = ['| 实验 | 位置 / 训练batch | 权重 | 完成轮次 | P | R | F1 | mAP50 | mAP75 | mAP50-95 | ΔmAP50-95 (pp) |',
             '|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|',
             *preserved_rows]
    scale, precision = (100, 2) if percent else (1, 4)
    for record in records:
        cells = ' | '.join(f'{scale*record[scope][key]:.{precision}f}' for key in METRICS)
        delta = gain(record, records, scope)
        delta_text = '—' if delta is None else f'{delta:+.2f}'
        location = '服务器' if record['experiment'] == 'M1-000-server' else '本机'
        lines.append(f'| {record["experiment"]} | {location} / {record["training_batch"]} | {record["checkpoint"]} | '
                     f'{record["completed_epoch"]} | {cells} | {delta_text} |')
    return '\n'.join(lines) + '\n'


def class_table(records, split, preserved_rows=()):
    lines = [f'| 实验 | 位置 / 训练batch | 权重 | 完成轮次 | {split} 类别 | GT框数 | P | R | F1 | AP50 | AP75 | AP50-95 | ΔAP50-95 (pp) |',
             '|---|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|',
             *preserved_rows]
    for record in records:
        baseline = reference(record, records)
        for c in record['per_class']:
            b = next((r for r in baseline['per_class'] if r['class'] == c['class']), None) if baseline else None
            delta = '—' if b is None else f'{100*(c["mAP50-95"]-b["mAP50-95"]):+.2f}'
            cells = ' | '.join(f'{100*c[key]:.2f}' for key in METRICS)
            location = '服务器' if record['experiment'] == 'M1-000-server' else '本机'
            lines.append(f'| {record["experiment"]} | {location} / {record["training_batch"]} | '
                         f'{record["checkpoint"]} | {record["completed_epoch"]} | '
                         f'{c["class"]} | {c["support"]} | {cells} | {delta} |')
    return '\n'.join(lines) + '\n'


def collect_server(split):
    """只读历史方法一服务器基线，不将同文件中的方法二结果并入报告。"""
    if not SERVER_SUMMARY.exists():
        return []
    source = next(r for r in json.loads(SERVER_SUMMARY.read_text())['records']
                  if r['experiment'] == 'M1-000-server')
    metrics = source['evals'][split]
    inventory = json.loads((QUEUE / 'dataset-inventory.json').read_text())[split]
    classes = ['broken', 'flash', 'string']
    return [dict(experiment=source['experiment'], location=source['location'],
                 training_batch=source['batch'], checkpoint='best', split=split,
                 completed_epoch=source['best_epoch'], overall=metrics['overall'],
                 defect_macro=metrics['defect_macro'],
                 per_class=[{'class_id': i, 'class': name, 'support': inventory['support'][i],
                             **metrics[name]} for i, name in enumerate(classes)])]


def replace_table(text, heading, table, index=0):
    start = text.index(heading)
    end = text.find('\n## ', start + len(heading))
    end = len(text) if end < 0 else end
    section = text[start:end]
    tables = list(re.finditer(r'^\|[^\n]*\n(?:\|[^\n]*(?:\n|$))*', section, re.M))
    selected = tables[index]
    section = section[:selected.start()] + table + section[selected.end():]
    return text[:start] + section + text[end:]


def update_local_sections(text, state, records_by_split):
    """更新本机表及已有服务器详细对照，保留总体服务器行与人工分析。"""
    ending = f'；结束时间：{state["ended_at"]}' if state.get('ended_at') else ''
    text = re.sub(r'^本机队列状态：.*$',
                  f'本机队列状态：`{state["status"]}`{ending}。',
                  text, count=1, flags=re.M)
    for split, heading in [('val', '## val（选权重依据）'), ('test', '## test（最终评价）')]:
        records = records_by_split[split]
        if not records:
            continue
        start = text.index(heading)
        end = text.find('\n## ', start + len(heading))
        section = text[start:len(text) if end < 0 else end]
        server_rows = re.findall(r'^\| M1-000-server \|[^\n]*', section, re.M)
        text = replace_table(text, heading, metric_table(records, preserved_rows=server_rows))
        combined = collect_server(split) + records
        for detail_heading, scope in [(f'## {split} 缺陷宏平均（broken / flash）', 'defect_macro'),
                                      (f'## {split} 逐类详细结果', 'per_class')]:
            if detail_heading not in text:
                continue
            start = text.index(detail_heading)
            end = text.find('\n## ', start + len(detail_heading))
            section = text[start:len(text) if end < 0 else end]
            preserved = [] if combined[0]['experiment'] == 'M1-000-server' else re.findall(
                r'^\| M1-000-server \|[^\n]*', section, re.M)
            table = (class_table(combined, split, preserved) if scope == 'per_class' else
                     metric_table(combined, scope, preserved_rows=preserved))
            text = replace_table(text, detail_heading, table)
    return text


def refresh_plot(records, split):
    """本机对照图只画best，与服务器的训练配置分开。"""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    records = [r for r in records if r['checkpoint'] == 'best']
    if not records:
        return
    fig, ax = plt.subplots(figsize=(9, 4))
    ax.bar([r['experiment'] for r in records], [r['overall']['mAP50-95'] for r in records])
    ax.set(ylabel='mAP50-95', ylim=(0, 1), title=f'EPRI no-good / best.pt / {split} / local batch=4')
    fig.tight_layout()
    fig.savefig(FIGURES / f'comparison-{split}.png', dpi=160)
    plt.close(fig)


def sync_main(state=None, refresh_plots=False):
    if state is None:
        state = json.loads((QUEUE / 'status.json').read_text())
    original = REPORT.read_text()
    records_by_split = {split: collect(state, split) for split in ['val', 'test']}
    text = update_local_sections(original, state, records_by_split)
    FIGURES.mkdir(parents=True, exist_ok=True)
    for split, records in records_by_split.items():
        if not records:
            continue
        rows = []
        for r in records:
            row = {k: r[k] for k in ['experiment', 'location', 'training_batch', 'checkpoint', 'split']}
            row.update(completed_epoch=r['completed_epoch'], **r['overall'],
                       defect_mAP50=r['defect_macro']['mAP50'], defect_mAP50_95=r['defect_macro']['mAP50-95'],
                       gain_mAP50_95_pp=gain(r, records))
            rows.append(row)
        csv_path = FIGURES / f'overall-{split}.csv'
        with csv_path.open('w', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        export_details(collect_server(split) + records, split)
        if refresh_plots:
            refresh_plot(records, split)
    if text != original:
        temporary = REPORT.with_suffix('.tmp')
        temporary.write_text(text)
        temporary.replace(REPORT)
    return state


def export_details(records, split):
    """保留0～1量纲；逐类与缺陷宏平均各按split独立导出。"""
    for scope, filename in [('defect_macro', 'defect'), ('per_class', 'per-class')]:
        rows = []
        for record in records:
            baseline = reference(record, records)
            entries = record['per_class'] if scope == 'per_class' else [record[scope]]
            for entry in entries:
                row = {k: record[k] for k in ['experiment', 'location', 'training_batch',
                                              'checkpoint', 'split', 'completed_epoch']}
                row['reference'] = baseline['experiment'] if baseline else ''
                if scope == 'per_class':
                    row.update({'class': entry['class'], 'support': entry['support']})
                    base = next((c for c in baseline['per_class']
                                 if c['class'] == entry['class']), None) if baseline else None
                else:
                    row['scope'] = scope
                    base = baseline[scope] if baseline else None
                row.update({key: entry[key] for key in METRICS})
                row.update({f'delta_{key}_pp': 100*(entry[key]-base[key]) if base else None
                            for key in METRICS})
                rows.append(row)
        with (FIGURES / f'{filename}-{split}.csv').open('w', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--follow', action='store_true', help='跟随现有队列自动更新；不重启训练')
    args = parser.parse_args()
    lock = (QUEUE / 'table-sync.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    previous = None
    while True:
        paths = [REPORT, QUEUE / 'status.json', QUEUE / 'dataset-inventory.json', SERVER_SUMMARY]
        state = json.loads((QUEUE / 'status.json').read_text())
        paths += [p for job in state['jobs'] for p in Path(job['output']).glob('*-*.json')]
        signature = tuple((str(p), p.stat().st_mtime_ns) for p in paths if p.exists())
        if signature != previous:
            state = sync_main()
            previous = signature
        if not args.follow or state['status'] in ['completed', 'completed_with_failures', 'failed', 'interrupted']:
            return
        time.sleep(1)


if __name__ == '__main__':
    main()
