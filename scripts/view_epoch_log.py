"""只读查看原生日志：每轮保留训练表、验证表和ETA，逐字保留原行。"""
import argparse
import codecs
import json
import re
import sys
import time
from collections import deque
from pathlib import Path


class EpochBlocks:
    def __init__(self):
        self.lines = {}
        self.pending = ''
        self.decoder = codecs.getincrementaldecoder('utf-8')(errors='replace')
        self.last_epoch = None

    def feed(self, data):
        records = re.split(r'[\r\n]', self.pending + self.decoder.decode(data))
        self.pending = records.pop()
        blocks = []
        for line in records:
            if re.search(r'Epoch\s+GPU_mem', line):
                self.lines = {'header': line}
            elif re.match(r'^\s*\d+/\d+\s+', line):
                self.lines['train'] = line
            elif 'Class' in line and 'Instances' in line and 'mAP50' in line:
                self.lines['validation'] = line
            elif re.match(r'^\s*all\s+\d+\s+\d+\s+', line):
                self.lines['metrics'] = line
            elif '[ETA] epoch ' in line:
                matched = re.search(r'\[ETA\] epoch (\d+)/(\d+)', line)
                if not matched:
                    continue
                epoch = matched.group(0)
                keys = ['header', 'train', 'validation', 'metrics']
                if epoch != self.last_epoch and all(k in self.lines for k in keys):
                    blocks.append('\n' + '\n'.join(self.lines[k] for k in keys) + '\n' + line + '\n')
                    self.last_epoch = epoch
                self.lines = {}
        return blocks


def open_log(path, last):
    reader = EpochBlocks()
    recent = deque(maxlen=last)
    stream = path.open('rb')
    try:
        while True:
            chunk = stream.read(65536)
            if not chunk:
                break
            recent.extend(reader.feed(chunk))
        for block in recent:
            print(block, end='', flush=True)
    except BaseException:
        stream.close()
        raise
    return stream, reader


def drain_log(stream, reader):
    while True:
        chunk = stream.read(65536)
        if not chunk:
            return
        for block in reader.feed(chunk):
            print(block, end='', flush=True)


def queue_log(state):
    if 'experiments' in state:
        experiments = state['experiments']
        current = next((exp for exp in experiments if exp.get('state') in {
            'training', 'evaluating_val', 'evaluating_test'}), None)
        if current is None:
            current = next((exp for exp in reversed(experiments)
                            if exp.get('state') != 'pending'), None)
        if current is None:
            return None, '等待首个实验开始'
        return f'{current["id"]}-train.log', f'{current["id"]} / {current.get("state", "等待")}'
    jobs = state.get('jobs', [])
    current = next((job for job in jobs if job.get('status') == 'running'), None)
    if current is None:
        current = next((job for job in reversed(jobs)
                        if job.get('stages') or job.get('started_at')), None)
    if current is None:
        return None, '等待首个实验开始'
    stages = current.get('stages', [])
    training = [stage for stage in stages if stage.get('label') == 'train']
    log = training[-1].get('log') if training else current.get('log')
    active = next((stage for stage in reversed(stages) if stage.get('status') == 'running'), None)
    phase = active.get('label', 'train') if active else current.get('status', '等待')
    return log, f'{current.get("id", "实验")} / {phase}'


def view_queue(status, last, follow):
    stream = reader = current_path = None
    previous_notice = None
    try:
        while True:
            # 队列以原子替换方式写状态；同时容忍启动时尚未生成状态文件。
            try:
                state = json.loads(status.read_text())
            except (FileNotFoundError, json.JSONDecodeError):
                if not follow:
                    raise
                time.sleep(0.25)
                continue
            log, phase = queue_log(state)
            queue_state = state.get('state', state.get('status', 'unknown'))
            notice = (queue_state, phase)
            if notice != previous_notice:
                print(f'\n[队列] {phase} | {queue_state}', flush=True)
                if state.get('error'):
                    print(f'[错误] {state["error"]}', flush=True)
                previous_notice = notice
            if stream is not None:
                drain_log(stream, reader)
            if log:
                path = Path(log)
                if not path.is_absolute() and not path.exists():
                    path = status.parent / path
                if path != current_path and path.is_file():
                    if stream is not None:
                        stream.close()
                    print(f'[日志] {path}', flush=True)
                    stream, reader = open_log(path, last)
                    current_path = path
            if not follow or queue_state in {
                    'completed', 'completed_with_failures', 'failed', 'interrupted'}:
                return
            time.sleep(0.25)
    finally:
        if stream is not None:
            stream.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('log', type=Path, help='原始日志、队列目录或队列 status.json；队列模式自动切换实验')
    parser.add_argument('--last', type=int, default=5, help='初始显示最近几轮；切换实验时同样生效')
    parser.add_argument('--follow', '-f', action='store_true')
    args = parser.parse_args()
    if args.last < 1:
        parser.error('--last 必须大于0')
    if args.log.is_dir() or args.log.suffix == '.json':
        status = args.log / 'status.json' if args.log.is_dir() else args.log
        view_queue(status, args.last, args.follow)
        return
    stream, reader = open_log(args.log, args.last)
    try:
        while args.follow:
            drain_log(stream, reader)
            time.sleep(0.25)
    finally:
        stream.close()


if __name__ == '__main__':
    try:
        main()
    except KeyboardInterrupt:
        pass
