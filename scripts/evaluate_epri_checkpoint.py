#!/usr/bin/env python
"""补评本机 EPRI no-good 的指定检查点，不修改在运行的训练队列。"""
import argparse
import csv
import json
import runpy
import shlex
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from run_epri_no_good_series import DATA, EXPERIMENTS, METRICS, QUEUE, digest, run_dir, write_csv, write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('experiment', choices=[e for e, _ in EXPERIMENTS])
    parser.add_argument('--checkpoint', choices=['best', 'last'], default='last')
    parser.add_argument('--split', choices=['val', 'test'], default='test')
    parser.add_argument('--batch', type=int, default=4)
    parser.add_argument('--workers', type=int, default=0)
    args = parser.parse_args()
    if args.batch < 1 or args.workers < 0:
        parser.error('batch must be positive and workers nonnegative')
    run = run_dir(args.experiment)
    weights = run / 'weights' / f'{args.checkpoint}.pt'
    output = ROOT / 'runs/val' / f'{run.name}-{args.checkpoint}-{args.split}'
    if output.exists() or (run / f'{args.checkpoint}-{args.split}.json').exists():
        raise FileExistsError(f'评价结果已存在，拒绝覆盖: {output}')
    manifest = json.loads((run / 'archive.json').read_text())
    archived = next(r for r in manifest['weights'] if Path(r['source']).name == weights.name)
    if digest(weights) != archived['sha256'] or digest(archived['archive']) != archived['sha256']:
        raise RuntimeError('检查点或归档的 SHA256 不一致')
    with (run / 'results.csv').open() as stream:
        history = [{k.strip(): float(v) for k, v in row.items()} for row in csv.DictReader(stream)]
    if int(history[-1]['epoch']) != 220:
        raise RuntimeError('训练未完成220轮')
    best = max(history, key=lambda r: .1*r['metrics/mAP50(B)'] + .9*r['metrics/mAP50-95(B)'])
    epoch = 220 if args.checkpoint == 'last' else int(best['epoch'])
    command = [sys.executable, str(ROOT / 'val.py'), '--weights', str(weights), '--data', str(DATA),
               '--split', args.split, '--batch', str(args.batch), '--workers', str(args.workers),
               '--imgsz', '640', '--name', output.name]
    write_json(run / f'{args.checkpoint}-{args.split}-command.json',
               {'command': command, 'weights_sha256': archived['sha256'], 'completed_epoch': epoch})
    print('[evaluation command]', shlex.join(command), flush=True)

    import numpy as np
    import torch
    from ultralytics.utils.callbacks.base import default_callbacks
    from ultralytics.utils.metrics import smooth
    capture = {}

    def collect(validator):
        capture.update(images=int(validator.seen),
                       support=np.asarray(validator.nt_per_class).astype(int).tolist())

    default_callbacks['on_val_end'].append(collect)
    sys.argv = command[1:]
    ns = runpy.run_path(str(ROOT / 'val.py'), run_name='__main__')
    result = ns['result']
    if capture != json.loads((QUEUE / 'dataset-inventory.json').read_text())[args.split]:
        raise RuntimeError('实际评价图片或框数与数据清单不一致')
    box = result.box
    ids = np.asarray(box.ap_class_index, dtype=int)
    if ids.tolist() != [0, 1, 2]:
        raise RuntimeError(f'评价类别缺失: {ids}')
    per_class = []
    for i, class_id in enumerate(ids):
        per_class.append({'class_id': int(class_id), 'class': result.names[int(class_id)],
                          'support': capture['support'][int(class_id)],
                          'P': float(box.p[i]), 'R': float(box.r[i]), 'F1': float(box.f1[i]),
                          'mAP50': float(box.ap50[i]), 'mAP75': float(box.all_ap[i, 5]),
                          'mAP50-95': float(box.ap[i])})
    overall = {k: float(np.mean([r[k] for r in per_class])) for k in METRICS}
    defects = {k: float(np.mean([r[k] for r in per_class if r['class'] in ['broken', 'flash']]))
               for k in METRICS}
    confidence = None
    if hasattr(box, 'f1_curve') and hasattr(box, 'px'):
        index = int(smooth(np.asarray(box.f1_curve).mean(0), .1).argmax())
        confidence = float(np.asarray(box.px)[index])
    record = {'experiment': args.experiment + '-local', 'location': '本机', 'training_batch': 4,
              'evaluation_batch': args.batch, 'workers': args.workers, 'imgsz': 640, 'half': False,
              'checkpoint': args.checkpoint, 'completed_epoch': epoch, 'split': args.split,
              'command': command, 'data': str(DATA), 'weights': str(weights),
              'weights_sha256': digest(weights), 'overall': overall, 'defect_macro': defects,
              'per_class': per_class, 'capture': capture, 'save_dir': str(result.save_dir),
              'P_R_F1_confidence': confidence, 'speed_ms': result.speed,
              'GPU': torch.cuda.get_device_name(0), 'parameters': int(ns['n_p']), 'GFLOPs': float(ns['flops'])}
    if record['weights_sha256'] != archived['sha256']:
        raise RuntimeError('评价期间权重发生变化')
    write_json(run / f'{args.checkpoint}-{args.split}.json', record)
    write_json(Path(result.save_dir) / 'metrics.json', record)
    common = {'experiment': record['experiment'], 'checkpoint': args.checkpoint,
              'completed_epoch': epoch, 'split': args.split}
    write_csv(run / f'{args.checkpoint}-{args.split}.csv', [
        {**common, 'scope': 'overall', **overall}, {**common, 'scope': 'defect_macro', **defects}])
    write_csv(run / f'{args.checkpoint}-{args.split}-per-class.csv', per_class)
    print('EXACT_METRICS', json.dumps({'overall': overall, 'defect_macro': defects}), flush=True)


if __name__ == '__main__':
    main()
