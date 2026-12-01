#!/usr/bin/env python
"""核对 experiments.yaml 与实际训练参数是否一致。

对比来源：
  - train.py 的 FORMAL_ARGS（正式模式强制值）
  - ultralytics/cfg/default.yaml（在线增强、warmup、LR 调度等框架默认）
  - configs/experiments/*/experiments.yaml（实验清单）

用法:
    python scripts/check_experiment_configs.py
"""
import ast
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
TRAIN_PY = ROOT / 'train.py'
DEFAULT_YAML = ROOT / 'ultralytics/cfg/default.yaml'
MANIFESTS = [
    ROOT / 'configs/experiments/method1-epri/experiments.yaml',
    ROOT / 'configs/experiments/method1-power-defects/experiments.yaml',
]

AUG_KEYS = ['hsv_h', 'hsv_s', 'hsv_v', 'degrees', 'translate', 'scale', 'shear',
            'perspective', 'flipud', 'fliplr', 'mosaic', 'mixup', 'copy_paste']
FRAME_KEYS = ['rect', 'cache', 'single_cls', 'label_smoothing', 'close_mosaic',
              'cos_lr', 'lrf', 'momentum', 'warmup_epochs', 'warmup_momentum', 'warmup_bias_lr']


def load_yaml(path):
    return yaml.safe_load(Path(path).read_text(encoding='utf-8'))


def load_formal_args():
    tree = ast.parse(TRAIN_PY.read_text(encoding='utf-8'))
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(
                isinstance(t, ast.Name) and t.id == 'FORMAL_ARGS' for t in node.targets):
            return ast.literal_eval(node.value)
    raise SystemExit('train.py 中未找到 FORMAL_ARGS')


def load_server_env(path):
    out = {}
    for line in Path(path).read_text(encoding='utf-8').splitlines():
        line = line.strip()
        if not line or line.startswith('#') or '=' not in line:
            continue
        key, value = line.split('=', 1)
        out[key.strip()] = value.strip().strip('"').strip("'")
    return out


def same(a, b):
    if isinstance(a, float) or isinstance(b, float):
        try:
            return abs(float(a) - float(b)) < 1e-12
        except (TypeError, ValueError):
            return False
    return a == b


def check_manifest(path, formal, default):
    data = load_yaml(path)
    training = data['training']
    errors = []
    warnings = []

    def eq(label, actual, expected, source):
        if not same(actual, expected):
            errors.append(f'{label}: 清单={actual!r}，{source}={expected!r}')

    # 1) 与 train.py FORMAL_ARGS 对齐
    eq('epochs', training['epochs'], formal['epochs'], 'FORMAL_ARGS')
    eq('imgsz', training['imgsz'], formal['imgsz'], 'FORMAL_ARGS')
    eq('optimizer', training['optimizer'], formal['optimizer'], 'FORMAL_ARGS')
    eq('lr0', training['lr0'], formal['lr0'], 'FORMAL_ARGS')
    eq('weight_decay', training['weight_decay'], formal['weight_decay'], 'FORMAL_ARGS')
    eq('seed', training['seed'], formal['seed'], 'FORMAL_ARGS')
    eq('patience', training['patience'], formal['patience'], 'FORMAL_ARGS')
    eq('amp', training['amp'], formal['amp'], 'FORMAL_ARGS')
    eq('deterministic', training['deterministic'], formal['deterministic'], 'FORMAL_ARGS')
    eq('fraction', training['fraction'], formal['fraction'], 'FORMAL_ARGS')
    eq('lrf', training['lrf'], formal['lrf'], 'FORMAL_ARGS')
    eq('momentum', training['momentum'], formal['momentum'], 'FORMAL_ARGS')
    eq('warmup.iterations', training['warmup']['iterations'], formal['warmup_epochs'], 'FORMAL_ARGS')
    eq('warmup.momentum', training['warmup']['momentum'], formal['warmup_momentum'], 'FORMAL_ARGS')
    eq('warmup.bias_lr', training['warmup']['bias_lr'], formal['warmup_bias_lr'], 'FORMAL_ARGS')
    eq('lr_schedule.cos_lr', training['lr_schedule']['cos_lr'], formal['cos_lr'], 'FORMAL_ARGS')
    eq('lr_schedule.lrf', training['lr_schedule']['lrf'], formal['lrf'], 'FORMAL_ARGS')
    eq('close_mosaic', training['close_mosaic'], formal['close_mosaic'], 'FORMAL_ARGS')

    # 2) 与 default.yaml 对齐（框架实际生效值）
    # 清单里 warmup/LR 调度是嵌套结构，这里展开成 default.yaml 的扁平键
    flat = dict(training)
    flat['cos_lr'] = training['lr_schedule']['cos_lr']
    flat['warmup_epochs'] = training['warmup']['iterations']
    flat['warmup_momentum'] = training['warmup']['momentum']
    flat['warmup_bias_lr'] = training['warmup']['bias_lr']
    for key in FRAME_KEYS:
        if key not in default:
            errors.append(f'default.yaml 缺少 {key}')
            continue
        eq(key, flat[key], default[key], 'default.yaml')
    for key in AUG_KEYS:
        eq(f'online_augmentation.{key}', training['online_augmentation'][key], default[key], 'default.yaml')

    # 3) 框架特殊行为（不是 default.yaml 原值）
    if training['nbs'] != 'batch_size':
        errors.append(f"nbs 应记录为 'batch_size'（trainer 令 nbs=batch_size），清单={training['nbs']!r}")
    if training['pretrained'] is not False:
        errors.append(f'pretrained 应为 false（从零训练），清单={training["pretrained"]!r}')
    if training.get('formal') is not True:
        errors.append('formal 应为 true')

    # 4) batch/workers 以 server.env 为准；清单必须与之一致
    server_env = training.get('server_env')
    if not server_env:
        errors.append('缺少 training.server_env')
    elif not (ROOT / server_env).exists():
        errors.append(f'training.server_env 指向的文件不存在: {server_env}')
    else:
        env = load_server_env(ROOT / server_env)
        for key, env_key in (('batch', 'BATCH'), ('workers', 'WORKERS')):
            env_value = env.get(env_key)
            if env_value in (None, ''):
                errors.append(f'{server_env} 未填写 {env_key}')
                continue
            try:
                env_value = int(env_value)
            except ValueError:
                errors.append(f'{server_env}:{env_key} 不是整数: {env_value!r}')
                continue
            eq(f'{key} vs server.env', training.get(key), env_value, f'{server_env}:{env_key}')
        if not training.get('batch_policy'):
            warnings.append('缺少 batch_policy；建议注明“优先 32，失败才降低”')

    print(f'[check] {path.relative_to(ROOT)}')
    if errors:
        for e in errors:
            print(f'  [FAIL] {e}')
    for w in warnings:
        print(f'  [WARN] {w}')
    if not errors:
        print('  [OK] 与 train.py FORMAL_ARGS / default.yaml 一致')
    return errors


def main():
    formal = load_formal_args()
    default = load_yaml(DEFAULT_YAML)
    all_errors = []
    for path in MANIFESTS:
        all_errors += check_manifest(path, formal, default)
    if all_errors:
        print(f'\n共 {len(all_errors)} 处不一致')
        raise SystemExit(1)
    print('\n全部实验清单与实际训练参数一致')


if __name__ == '__main__':
    main()
