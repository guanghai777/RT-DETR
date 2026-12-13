"""调用原训练入口；140轮及以前每20轮、之后每5轮归档权重。"""
import csv
import hashlib
import json
import os
import runpy
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def save_milestone(trainer):
    completed = trainer.epoch + 1
    interval = 5 if completed > 140 else 20
    if completed % interval:
        return
    source = Path(trainer.last)
    dest = Path(trainer.wdir) / f'epoch{completed}.pt'
    if dest.exists():
        native_interval = 5 if completed > 140 else trainer.save_period
        if trainer.save_period < 1 or completed % native_interval:
            raise FileExistsError(dest)
    else:
        temporary = dest.with_suffix('.tmp')
        shutil.copy2(source, temporary)
        assert sha256(temporary) == sha256(source)
        temporary.replace(dest)
    digest = sha256(dest)
    run = Path(trainer.save_dir)
    exp = run.name.split('-insulator-')[0] + '-server2'
    central = ROOT / 'weights/insulator-4cls-no-glassdirty' / f'{exp}-epoch{completed:03d}.pt'
    central.parent.mkdir(parents=True, exist_ok=True)
    os.link(dest, central)
    manifest = run / 'milestones.json'
    records = json.loads(manifest.read_text()) if manifest.exists() else []
    records.append({'completed_epoch': completed, 'checkpoint_epoch_index': trainer.epoch,
                    'path': str(dest), 'archive_path': str(central), 'sha256': digest,
                    'bytes': dest.stat().st_size, 'optimizer_retained': True})
    temp = manifest.with_suffix('.tmp')
    temp.write_text(json.dumps(records, indent=2, ensure_ascii=False) + '\n')
    temp.replace(manifest)
    with Path(trainer.csv).open() as f:
        rows = [{k.strip(): v.strip() for k, v in row.items()} for row in csv.DictReader(f)]
    selected = [row for row in rows
                if int(row['epoch']) % (5 if int(row['epoch']) > 140 else 20) == 0]
    with (run / 'milestones-val.csv').open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(selected)


if __name__ == '__main__':
    from ultralytics.utils.callbacks.base import default_callbacks
    default_callbacks['on_model_save'].append(save_milestone)
    sys.argv[0] = str(ROOT / 'train.py')
    runpy.run_path(sys.argv[0], run_name='__main__')
