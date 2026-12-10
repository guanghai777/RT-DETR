"""调用原训练入口，并按实际完成轮次另存每20轮权重。"""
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
    if completed % 20:
        return
    source = Path(trainer.last)
    dest = Path(trainer.wdir) / f'epoch{completed:03d}.pt'
    if dest.exists():
        raise FileExistsError(dest)
    temporary = dest.with_suffix('.tmp')
    shutil.copy2(source, temporary)
    digest = sha256(temporary)
    assert digest == sha256(source)
    temporary.replace(dest)
    run = Path(trainer.save_dir)
    exp = run.name.split('-insulator-')[0].removeprefix('local-') + '-local'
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
    selected = [row for row in rows if int(row['epoch']) % 20 == 0]
    with (run / 'milestones-val.csv').open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(selected)


if __name__ == '__main__':
    from ultralytics.utils.callbacks.base import default_callbacks
    default_callbacks['on_model_save'].append(save_milestone)
    sys.argv[0] = str(ROOT / 'train.py')
    runpy.run_path(sys.argv[0], run_name='__main__')
