#!/usr/bin/env python
"""七组正式实验的模型加载、640 forward/backward 与显存测试。

用途：
  1) 服务器上确认 EPRI 5 组 + power-defects 2 组配置都能构建、nc 正确；
  2) 在候选 batch 下做 640 forward + backward + AdamW step，记录峰值显存；
  3) 用 --batches 扫描候选 batch，为 configs/experiments/server.env 提供实测依据。

示例（项目根目录，激活环境后）:
    # 只构建/核对七组 nc，不做反向
    python scripts/check_formal_models.py --no-backward

    # 在 batch=16 下测试七组 forward/backward 峰值显存
    python scripts/check_formal_models.py --batch 16 --device 0

    # 扫描候选 batch（默认七组都测；可用 --sweep-ids 限定）
    python scripts/check_formal_models.py --batches 32 24 16 8 4 --device 0 \
        --json-out runs/server-check/batch-sweep.json

注意：这里只做单步 forward/backward，不启动正式训练；真实训练显存通常会略高。
"""
import argparse
import gc
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
import sys
sys.path.insert(0, str(ROOT))

import torch
import yaml
from ultralytics.nn.tasks import RTDETRDetectionModel

EPRI_DATA = ROOT / 'configs/datasets/EPRI_v11_mirror4.yaml'
PD9_DATA = ROOT / 'configs/datasets/power-defects-9cls.yaml'
EPRI_DIR = ROOT / 'configs/experiments/method1-epri/models'
PD9_DIR = ROOT / 'configs/experiments/method1-power-defects/models'

EXPERIMENTS = {
    'M1-000': (EPRI_DIR / 'M1-000-rtdetr-r18.yaml', EPRI_DATA),
    'M1-100': (EPRI_DIR / 'M1-100-c2f-lglb.yaml', EPRI_DATA),
    'M1-010': (EPRI_DIR / 'M1-010-rfpn.yaml', EPRI_DATA),
    'M1-001': (EPRI_DIR / 'M1-001-lrsa.yaml', EPRI_DATA),
    'M1-111': (EPRI_DIR / 'M1-111-full.yaml', EPRI_DATA),
    'PD9-M1-000': (PD9_DIR / 'M1-000-rtdetr-r18-9cls.yaml', PD9_DATA),
    'PD9-M1-111': (PD9_DIR / 'M1-111-full-9cls.yaml', PD9_DATA),
}
EPRI_IDS = ['M1-000', 'M1-100', 'M1-010', 'M1-001', 'M1-111']
PD9_IDS = ['PD9-M1-000', 'PD9-M1-111']


def select_ids(spec):
    if spec == 'all':
        return list(EXPERIMENTS)
    if spec == 'epri':
        return list(EPRI_IDS)
    if spec == 'pd9':
        return list(PD9_IDS)
    return [x.strip() for x in spec.split(',') if x.strip()]


def read_yaml(path):
    return yaml.safe_load(Path(path).read_text(encoding='utf-8'))


def get_nc(cfg, name):
    names = cfg.get('names')
    nc = cfg.get('nc', len(names) if names is not None else None)
    if nc is None:
        raise SystemExit(f'{name}: 缺少 nc/names')
    if names is not None and len(names) != int(nc):
        raise SystemExit(f'{name}: nc={nc} 与 names 长度 {len(names)} 不一致')
    return int(nc), names


def synthetic_batch(batch, device, nc, boxes_per_image=5):
    n = batch * boxes_per_image
    # 中心在 [0.15, 0.85]，宽高在 [0.05, 0.30]，保证框完整落在图内
    xywh = torch.cat([torch.rand(n, 2, device=device) * 0.7 + 0.15,
                      torch.rand(n, 2, device=device) * 0.25 + 0.05], dim=1)
    return {
        'img': torch.rand(batch, 3, 640, 640, device=device),
        'cls': torch.randint(0, nc, (n,), device=device),
        'bboxes': xywh,
        'batch_idx': torch.arange(batch, device=device).repeat_interleave(boxes_per_image),
    }


def normalize_device(device):
    if device is None:
        return 'cuda:0' if torch.cuda.is_available() else 'cpu'
    if str(device).isdigit():
        return f'cuda:{device}'
    return device


def run_one(exp_id, batch, device, no_backward=False):
    model_path, data_path = EXPERIMENTS[exp_id]
    data_nc, data_names = get_nc(read_yaml(data_path), f'数据 {data_path}')
    model_nc, _ = get_nc(read_yaml(model_path), f'模型 {model_path}')
    if model_nc != data_nc:
        return {'id': exp_id, 'status': 'nc_mismatch', 'model_nc': model_nc, 'data_nc': data_nc}

    model = RTDETRDetectionModel(str(model_path), nc=data_nc, verbose=False)
    model.nc = data_nc
    decoder = model.model[-1]
    row = {
        'id': exp_id,
        'status': 'loaded',
        'model': str(model_path.relative_to(ROOT)),
        'data': str(data_path.relative_to(ROOT)),
        'model_nc': model_nc,
        'data_nc': data_nc,
        'decoder_nc': getattr(decoder, 'nc', None),
        'params': sum(p.numel() for p in model.parameters()),
        'batch': batch,
        'peak_mem_gb': None,
        'forward': None,
        'backward': None,
        'loss': None,
    }
    if getattr(decoder, 'nc', None) != model_nc:
        row['status'] = 'decoder_nc_mismatch'
        return row

    if not no_backward:
        try:
            model.to(device).train()
            if torch.cuda.is_available() and str(device).startswith('cuda'):
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats(device)
            b = synthetic_batch(batch, device, data_nc)
            targets = {
                'cls': b['cls'],
                'bboxes': b['bboxes'],
                'batch_idx': b['batch_idx'],
                'gt_groups': [(b['batch_idx'] == i).sum().item() for i in range(batch)],
            }
            model.zero_grad(set_to_none=True)
            out = model.predict(b['img'], batch=targets)
            row['forward'] = 'ok'
            loss, items = model.loss(b, out)
            if not torch.isfinite(loss).all():
                row['status'] = 'non_finite_loss'
                return row
            loss.backward()
            grads = [p.grad for p in model.parameters() if p.grad is not None]
            if not grads or not all(torch.isfinite(g).all() for g in grads):
                row['status'] = 'bad_grad'
                return row
            opt = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-4)
            opt.step()
            opt.zero_grad(set_to_none=True)
            row.update(status='ok', backward='ok', loss=float(loss.detach().cpu()))
            if torch.cuda.is_available() and str(device).startswith('cuda'):
                row['peak_mem_gb'] = round(torch.cuda.max_memory_allocated(device) / 1e9, 3)
        except torch.cuda.OutOfMemoryError:
            row['status'] = 'oom'
        except RuntimeError as e:
            msg = str(e).lower()
            if 'out of memory' in msg:
                row['status'] = 'oom'
            elif 'nvml' in msg or 'cuda' in msg:
                # 6GB 旧卡/驱动在 OOM 边缘可能报 NVML/CUDA 内部错误；按显存不足处理
                row['status'] = 'cuda_error'
            else:
                row['status'] = f'error: {e}'
        finally:
            del model
            gc.collect()
            if torch.cuda.is_available():
                try:
                    torch.cuda.empty_cache()
                except Exception:
                    pass
    else:
        del model
        gc.collect()
    return row


def main():
    parser = argparse.ArgumentParser(description='七组正式实验加载/显存检查')
    parser.add_argument('--ids', default='epri', help="epri/pd9/all 或逗号分隔；默认 epri（power-defects 暂停）")
    parser.add_argument('--batch', type=int, default=None, help='单批显存测试的 batch')
    parser.add_argument('--batches', nargs='+', type=int, default=None, help='候选 batch 扫描')
    parser.add_argument('--sweep-ids', default='epri', help='--batches 时参与扫描的 ID，默认 epri')
    parser.add_argument('--device', default='0')
    parser.add_argument('--no-backward', action='store_true', help='只构建/核对 nc')
    parser.add_argument('--json-out', default=None)
    args = parser.parse_args()

    device = normalize_device(args.device)
    all_ids = list(EXPERIMENTS)
    ids = select_ids(args.ids)
    unknown = [x for x in ids if x not in EXPERIMENTS]
    if unknown:
        raise SystemExit(f'未知实验编号: {unknown}; 可用: {all_ids}')

    results = []
    if args.batches:
        sweep_ids = select_ids(args.sweep_ids)
        unknown = [x for x in sweep_ids if x not in EXPERIMENTS]
        if unknown:
            raise SystemExit(f'未知 sweep 编号: {unknown}; 可用: {all_ids}')
        print(f'[sweep] device={device}, batches={args.batches}, ids={sweep_ids}')
        for batch in args.batches:
            for exp_id in sweep_ids:
                row = run_one(exp_id, batch, device, no_backward=False)
                results.append(row)
                print(f'[{row["id"]}] batch={batch}: {row["status"]} '
                      f'peak={row.get("peak_mem_gb")}GB')
    else:
        if args.batch is None and not args.no_backward:
            raise SystemExit('请指定 --batch，或使用 --batches 扫描，或加 --no-backward')
        for exp_id in ids:
            row = run_one(exp_id, args.batch, device, no_backward=args.no_backward)
            results.append(row)
            print(f'[{row["id"]}] nc={row.get("model_nc")}/{row.get("data_nc")} '
                  f'decoder_nc={row.get("decoder_nc")} params={row.get("params"):,} '
                  f'status={row["status"]} peak={row.get("peak_mem_gb")}GB')

    allowed = {'ok', 'loaded', 'oom', 'cuda_error'} if args.batches else {'ok', 'loaded'}
    bad = [r for r in results if r['status'] not in allowed]
    if bad:
        print(f'[FAIL] {len(bad)} 组检查失败')
        sys.exit(1)

    selected_ids = sweep_ids if args.batches else ids
    payload = {'results': results, 'checked_ids': selected_ids}

    if args.no_backward:
        loaded = sum(r['status'] == 'loaded' for r in results)
        print(f'[summary] 已加载 {loaded}/{len(results)} 组（未做显存测试）')
    else:
        # 按 batch 汇总：只有该 batch 下“所有被扫描的组”都 ok，才算安全 batch
        by_batch = {}
        for row in results:
            by_batch.setdefault(row['batch'], []).append(row)
        safe_batches = []
        batch_peak = {}
        print()
        for batch in sorted(by_batch, reverse=True):
            rows = by_batch[batch]
            ok_count = sum(r['status'] == 'ok' for r in rows)
            peaks = [r['peak_mem_gb'] for r in rows if r.get('peak_mem_gb') is not None]
            batch_peak[batch] = max(peaks) if peaks else None
            if ok_count == len(rows):
                safe_batches.append(batch)
            print(f'[batch={batch}] ok={ok_count}/{len(rows)} '
                  f'max_peak={batch_peak[batch]}GB statuses={[r["status"] for r in rows]}')

        if args.batches:
            recommended = max(safe_batches) if safe_batches else None
            payload.update({
                'safe_batches': safe_batches,
                'recommended_batch': recommended,
                'batch_max_peak_gb': batch_peak,
                'note': 'safe_batches 仅当该 batch 下所有 checked_ids 都 ok 时才会列入',
            })
            print(f'[summary] 被扫描组={selected_ids}')
            print(f'[summary] 全组通过的安全 batch={safe_batches if safe_batches else "无"}')
            if recommended is not None:
                print(f'[summary] 建议最高安全 batch={recommended}（所有被扫描组均通过）')
            else:
                print('[summary] 没有所有组都通过的 batch；请继续降低 batch 或检查显存')

    if args.json_out:
        out = Path(args.json_out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding='utf-8')
        print(f'[json] {out}')


if __name__ == '__main__':
    main()
