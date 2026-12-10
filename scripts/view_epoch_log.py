"""只读查看原生日志：每轮保留训练表、验证表和ETA，逐字保留原行。"""
import argparse
import codecs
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('log', type=Path)
    parser.add_argument('--last', type=int, default=5, help='初始显示最近几轮')
    parser.add_argument('--follow', '-f', action='store_true')
    args = parser.parse_args()
    if args.last < 1:
        parser.error('--last 必须大于0')
    reader = EpochBlocks()
    recent = deque(maxlen=args.last)
    with args.log.open('rb') as stream:
        while True:
            chunk = stream.read(65536)
            if not chunk:
                break
            recent.extend(reader.feed(chunk))
        for block in recent:
            print(block, end='', flush=True)
        while args.follow:
            chunk = stream.read(65536)
            if chunk:
                for block in reader.feed(chunk):
                    print(block, end='', flush=True)
            else:
                time.sleep(0.25)


if __name__ == '__main__':
    try:
        main()
    except KeyboardInterrupt:
        pass
