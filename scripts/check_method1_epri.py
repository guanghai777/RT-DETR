#!/usr/bin/env python
"""方法1-EPRI 实验前置检查。

对 configs/experiments/method1-epri/models 下的 5 个模型：
  1) 校验数据配置为 4 类、类别名正确；
  2) 校验模型 yaml 的 nc=4、解码器参数与 0718 论文一致；
  3) 统计 Params / GFLOPs@640；
  4) 做 640 输入 forward + backward（可选 optimizer step），检查无损/无 NaN。

用法（项目根目录）:
    python scripts/check_method1_epri.py --device 0 --batch 4
    python scripts/check_method1_epri.py --device 0 --batch 32   # 显存探测
    python scripts/check_method1_epri.py --no-backward            # 只做构建/FLOPs
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch  # noqa: E402
import yaml  # noqa: E402

from ultralytics import RTDETR  # noqa: E402
from ultralytics.utils.torch_utils import model_info  # noqa: E402

DATA_YAML = ROOT / 'configs/datasets/EPRI_v11_mirror4.yaml'
MODEL_DIR = ROOT / 'configs/experiments/method1-epri/models'

MODELS = [
    ('M1-000', MODEL_DIR / 'M1-000-rtdetr-r18.yaml'),
    ('M1-100', MODEL_DIR / 'M1-100-c2f-lglb.yaml'),
    ('M1-010', MODEL_DIR / 'M1-010-rfpn.yaml'),
    ('M1-001', MODEL_DIR / 'M1-001-lrsa.yaml'),
    ('M1-111', MODEL_DIR / 'M1-111-full.yaml'),
]

EXPECTED_NAMES = ['broken', 'flash', 'good', 'string']
EXPECTED_DECODER_ARGS = [4, 256, 300, 4, 8, 3]


def check_data():
    data = yaml.safe_load(DATA_YAML.read_text(encoding='utf-8'))
    assert data['nc'] == 4, f'EPRI data nc={data["nc"]}, expected 4'
    assert data['names'] == EXPECTED_NAMES, f'names={data["names"]}'
    print(f'[data] OK nc=4 names={data["names"]}')
    return data


def check_model_yaml(path):
    cfg = yaml.safe_load(path.read_text(encoding='utf-8'))
    assert cfg['nc'] == 4, f'{path.name}: nc={cfg["nc"]}'
    decoder = [ln for ln in cfg['head'] if ln[2] == 'RTDETRDecoder']
    assert len(decoder) == 1, f'{path.name}: decoder layer count={len(decoder)}'
    args = decoder[0][3]
    # yaml 里第一个参数是字符串 'nc'，parse_model 时才替换为 cfg['nc']
    assert args[0] == 'nc', f'{path.name}: decoder nc arg={args[0]}'
    assert args[1:6] == EXPECTED_DECODER_ARGS[1:], f'{path.name}: decoder args={args}'
    return cfg


def synthetic_batch(batch, device, boxes_per_image=5, nc=4):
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


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--device', default='0', help="'0' / 'cpu'")
    parser.add_argument('--batch', type=int, default=4)
    parser.add_argument('--no-backward', action='store_true')
    parser.add_argument('--only', default=None, help='逗号分隔的实验编号，如 M1-000,M1-111')
    parser.add_argument('--json-out', default=None)
    args = parser.parse_args()

    check_data()
    device = torch.device('cpu' if args.device == 'cpu' else f'cuda:{args.device}')
    results = []

    selected = set(args.only.split(',')) if args.only else None
    for exp_id, path in MODELS:
        if selected and exp_id not in selected:
            continue
        cfg = check_model_yaml(path)
        # 参数/GFLOPs 用 fuse 后的模型统计（与 tools/get_all_yaml_param_and_flops.py、val.py 口径一致）。
        # 注意：fuse 后再做 backward 会触发 CPU/CUDA 设备不一致，因此统计与训练检查用两个独立实例。
        info_model = RTDETR(str(path))
        info_model.fuse()
        n_l, n_p, n_g, flops = model_info(info_model.model, verbose=True)
        del info_model

        model = RTDETR(str(path))
        nc = int(model.model.yaml['nc'])
        assert nc == 4, f'{exp_id}: built nc={nc}'
        # 训练时 DetectionTrainer.set_model_attributes 会挂上 model.nc；独立构建时需手动补
        model.model.nc = nc
        row = {
            'id': exp_id,
            'yaml': str(path.relative_to(ROOT)),
            'nc': nc,
            'layers': n_l,
            'params': n_p,
            'gflops_640': round(float(flops), 3),
            'batch': args.batch,
            'forward': None,
            'backward': None,
            'loss': None,
            'peak_mem_gb': None,
        }
        print(f'[{exp_id}] nc={nc} params={n_p:,} GFLOPs={flops:.2f} yaml={path.name}')

        if not args.no_backward:
            model.model.to(device).train()
            if device.type == 'cuda':
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats(device)
            batch = synthetic_batch(args.batch, device)
            targets = {
                'cls': batch['cls'],
                'bboxes': batch['bboxes'],
                'batch_idx': batch['batch_idx'],
                'gt_groups': [(batch['batch_idx'] == i).sum().item() for i in range(args.batch)],
            }
            model.model.zero_grad(set_to_none=True)
            # 训练模式下必须把 GT 传给 decoder，否则 denoising 分支没有 batch 输入
            out = model.model.predict(batch['img'], batch=targets)
            row['forward'] = 'ok'
            loss, loss_items = model.model.loss(batch, out)
            assert torch.isfinite(loss).all(), f'{exp_id}: non-finite loss {loss}'
            loss.backward()
            grads = [p.grad for p in model.model.parameters() if p.grad is not None]
            assert grads, f'{exp_id}: no gradients'
            assert all(torch.isfinite(g).all() for g in grads), f'{exp_id}: non-finite gradient'
            optimizer = torch.optim.AdamW(model.model.parameters(), lr=1e-4, weight_decay=1e-4)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            row['backward'] = 'ok'
            row['loss'] = float(loss.detach().cpu())
            row['loss_items'] = [float(x) for x in loss_items.detach().cpu()]
            if device.type == 'cuda':
                row['peak_mem_gb'] = round(torch.cuda.max_memory_allocated(device) / 1e9, 3)
            print(f'[{exp_id}] forward/backward OK loss={row["loss"]:.4f} '
                  f'peak={row["peak_mem_gb"]}GB batch={args.batch}')
        results.append(row)
        del model
        if device.type == 'cuda':
            torch.cuda.empty_cache()

    if args.json_out:
        Path(args.json_out).write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding='utf-8')
        print(f'[json] {args.json_out}')


if __name__ == '__main__':
    main()
