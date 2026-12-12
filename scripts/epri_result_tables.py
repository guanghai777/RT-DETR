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
REPORT = ROOT / 'docs/reports/method1-epri-no-good-local.md'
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
                selected = max(history, key=lambda r: .1*r['metrics/mAP50(B)']+.9*r['metrics/mAP50-95(B)'])
                record['completed_epoch'] = int(selected['epoch'])
            records.append(record)
    return records


def gain(record, records, scope='overall', key='mAP50-95'):
    baseline = next((r for r in records if r['experiment'] == 'M1-000-local'
                     and r['checkpoint'] == record['checkpoint']), None)
    if baseline is None:
        return None
    return 100 * (record[scope][key] - baseline[scope][key])


def metric_table(records, scope='overall', percent=True):
    lines = ['| 实验 | 权重 | 完成轮次 | P | R | F1 | mAP50 | mAP75 | mAP50-95 | ΔmAP50-95 (pp) |',
             '|---|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    scale, precision = (100, 2) if percent else (1, 4)
    for record in records:
        cells = ' | '.join(f'{scale*record[scope][key]:.{precision}f}' for key in METRICS)
        delta = gain(record, records, scope)
        delta_text = '—' if delta is None else f'{delta:+.2f}'
        lines.append(f'| {record["experiment"]} | {record["checkpoint"]} | '
                     f'{record["completed_epoch"]} | {cells} | {delta_text} |')
    return '\n'.join(lines) + '\n'


def class_table(records):
    lines = ['| 实验 | 权重 | 完成轮次 | test 类别 | GT框数 | P | R | F1 | AP50 | AP75 | AP50-95 | ΔAP50-95 (pp) |',
             '|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for record in records:
        baseline = next((r for r in records if r['experiment'] == 'M1-000-local'
                         and r['checkpoint'] == record['checkpoint']), None)
        for c in record['per_class']:
            b = next((r for r in baseline['per_class'] if r['class'] == c['class']), None) if baseline else None
            delta = '—' if b is None else f'{100*(c["mAP50-95"]-b["mAP50-95"]):+.2f}'
            cells = ' | '.join(f'{100*c[key]:.2f}' for key in METRICS)
            lines.append(f'| {record["experiment"]} | {record["checkpoint"]} | {record["completed_epoch"]} | '
                         f'{c["class"]} | {c["support"]} | {cells} | {delta} |')
    return '\n'.join(lines) + '\n'


def replace_table(text, heading, table, index=0):
    start = text.index(heading)
    end = text.find('\n## ', start + len(heading))
    end = len(text) if end < 0 else end
    section = text[start:end]
    tables = list(re.finditer(r'^\|[^\n]*\n(?:\|[^\n]*(?:\n|$))*', section, re.M))
    selected = tables[index]
    section = section[:selected.start()] + table + section[selected.end():]
    return text[:start] + section + text[end:]


def sync_main():
    state = json.loads((QUEUE / 'status.json').read_text())
    text = REPORT.read_text()
    if state.get('ended_at'):
        text = re.sub(r'^更新时间：.*$',
                      f'更新时间：{state["ended_at"]}；队列状态：`{state["status"]}`。',
                      text, count=1, flags=re.M)
    # 原队列写文件不是原子替换；完整报告尚未写完时等下一次检查。
    if '## 复现与归档' not in text:
        return state
    for split, heading in [('val', '## val（选权重依据）'), ('test', '## test（最终评价）')]:
        records = collect(state, split)
        if not records:
            continue
        text = replace_table(text, heading, metric_table(records, percent=False))
        rows = []
        for r in records:
            row = {k: r[k] for k in ['experiment', 'location', 'training_batch', 'checkpoint', 'split']}
            row.update(completed_epoch=r['completed_epoch'], **r['overall'],
                       defect_mAP50=r['defect_macro']['mAP50'], defect_mAP50_95=r['defect_macro']['mAP50-95'],
                       gain_mAP50_95_pp=gain(r, records))
            rows.append(row)
        csv_path = ROOT / 'docs/assets/epri-no-good-method1-local' / f'overall-{split}.csv'
        with csv_path.open('w', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    text = text.replace('表中数值为独立重评 best.pt 的结果，val 与 test 分开。',
                        '已评价的 best/last 在各 split 的原表中合并列出，并标明权重与完成轮次；val 与 test 分开。'
                        'best 仍由 val 选择；last 仅作末轮参考。没有同权重类型的基线时，增益列记为“—”。')
    if text != REPORT.read_text():
        temporary = REPORT.with_suffix('.tmp')
        temporary.write_text(text)
        temporary.replace(REPORT)
    return state


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--follow', action='store_true', help='跟随现有队列自动更新；不重启训练')
    args = parser.parse_args()
    lock = (QUEUE / 'table-sync.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    previous = None
    while True:
        paths = [REPORT, QUEUE / 'status.json']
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
