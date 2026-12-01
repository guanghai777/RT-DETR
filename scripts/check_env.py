#!/usr/bin/env python
"""部署/正式训练自检：依赖、CUDA、数据集、模型构建与 640 forward。

用法（项目根目录）:
    # 默认检查 EPRI 四分类 + 完整方法1
    python scripts/check_env.py --forward

    # 指定 EPRI 基线
    python scripts/check_env.py \
        --model configs/experiments/method1-epri/models/M1-000-rtdetr-r18.yaml \
        --data  configs/datasets/EPRI_v11_mirror4.yaml --forward

    # 指定 power-defects 九分类
    python scripts/check_env.py \
        --model configs/experiments/method1-power-defects/models/M1-111-full-9cls.yaml \
        --data  configs/datasets/power-defects-9cls.yaml --forward --deep

检查项:
  1) 依赖包、CUDA/GPU；
  2) 数据 yaml 的 train/val/test 路径、图像/label 数量、类别 id 与坐标；
  3) --deep 时逐图检查 JPEG/PNG 文件头；
  4) 模型 yaml 的 nc、decoder nc、与数据 nc 是否一致；
  5) --forward 时做 1×3×640×640 前向并打印输出类别维。
"""
import argparse
import importlib
import sys
import traceback
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

DEFAULT_MODEL = ROOT / 'configs/experiments/method1-epri/models/M1-111-full.yaml'
DEFAULT_DATA = ROOT / 'configs/datasets/EPRI_v11_mirror4.yaml'

REQUIRED = [
    'torch', 'torchvision', 'numpy', 'cv2', 'yaml', 'matplotlib',
    'pandas', 'seaborn', 'tqdm', 'prettytable',
    # 魔改框架导入所需
    'einops', 'timm', 'pytorch_wavelets', 'dill', 'easydict', 'efficientnet_pytorch',
]

IMG_EXTS = {'.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff', '.webp'}
errors = []
warnings_list = []


def ok(msg):
    print(f'  [OK]   {msg}')


def warn(msg):
    print(f'  [WARN] {msg}')
    warnings_list.append(msg)


def fail(msg):
    print(f'  [FAIL] {msg}')
    errors.append(msg)


def resolve_existing(value):
    p = Path(value).expanduser()
    return str(p.resolve()) if p.exists() else value


def load_yaml(path):
    import yaml
    return yaml.safe_load(Path(path).read_text(encoding='utf-8'))


def get_nc(cfg, name):
    names = cfg.get('names')
    nc = cfg.get('nc', len(names) if names is not None else None)
    if nc is None:
        raise ValueError(f'{name}: 缺少 nc/names')
    if names is not None and len(names) != int(nc):
        raise ValueError(f'{name}: nc={nc} 与 names 长度 {len(names)} 不一致')
    return int(nc), names


def split_dirs(data_path, cfg):
    """把 data yaml 里的 train/val/test 解析成绝对目录。"""
    base = Path(cfg.get('path') or Path(data_path).parent)
    if not base.is_absolute():
        base = (Path(data_path).parent / base).resolve()
    out = {}
    for split in ('train', 'val', 'test'):
        value = cfg.get(split)
        if not value:
            raise ValueError(f'数据 yaml 缺少 {split}')
        p = Path(value)
        out[split] = p.resolve() if p.is_absolute() else (base / p).resolve()
    return out


def labels_dir(images_dir):
    parts = list(Path(images_dir).parts)
    if 'images' not in parts:
        raise ValueError(f'无法从 {images_dir} 推断 labels 目录（路径中缺少 images）')
    idx = max(i for i, p in enumerate(parts) if p == 'images')
    parts[idx] = 'labels'
    return Path(*parts)


def image_magic_ok(path):
    suffix = path.suffix.lower()
    head = path.open('rb').read(12)
    if suffix in ('.jpg', '.jpeg'):
        return head[:3] == b'\xff\xd8\xff'
    if suffix == '.png':
        return head[:8] == b'\x89PNG\r\n\x1a\n'
    if suffix == '.bmp':
        return head[:2] == b'BM'
    if suffix in ('.tif', '.tiff'):
        return head[:4] in (b'II*\x00', b'MM\x00*')
    if suffix == '.webp':
        return head[:4] == b'RIFF' and head[8:12] == b'WEBP'
    return False


def check_dataset(data_path, deep=False):
    cfg = load_yaml(data_path)
    nc, names = get_nc(cfg, f'数据 {data_path}')
    ok(f'数据配置: {data_path}')
    ok(f'类别数 nc={nc}: {names}')

    dirs = split_dirs(data_path, cfg)
    grand_images = grand_labels = grand_instances = 0
    for split, img_dir in dirs.items():
        if not img_dir.is_dir():
            fail(f'{split} 目录不存在: {img_dir}')
            continue
        images = [p for p in img_dir.iterdir() if p.is_file() and p.suffix.lower() in IMG_EXTS]
        if not images:
            fail(f'{split} 目录没有图像: {img_dir}')
            continue
        lab_dir = labels_dir(img_dir)
        if not lab_dir.is_dir():
            fail(f'{split} labels 目录不存在: {lab_dir}')
            continue
        labels = [p for p in lab_dir.iterdir() if p.is_file() and p.suffix == '.txt']
        img_stems = {p.stem for p in images}
        lab_stems = {p.stem for p in labels}
        missing = img_stems - lab_stems
        orphan = lab_stems - img_stems
        if missing:
            fail(f'{split}: {len(missing)} 张图缺 label，例如 {sorted(missing)[:3]}')
        if orphan:
            fail(f'{split}: {len(orphan)} 个 label 没有对应图，例如 {sorted(orphan)[:3]}')

        class_counts = Counter()
        instances = 0
        bad_lines = 0
        zero_area = 0
        zero_examples = []
        bad_headers = 0
        for lab in labels:
            lines = [ln.strip() for ln in lab.read_text(encoding='utf-8').splitlines() if ln.strip()]
            if not lines:
                bad_lines += 1
                continue
            for line_no, ln in enumerate(lines, 1):
                parts = ln.split()
                if len(parts) != 5:
                    bad_lines += 1
                    continue
                try:
                    cid = int(float(parts[0]))
                    xywh = [float(x) for x in parts[1:]]
                except ValueError:
                    bad_lines += 1
                    continue
                if not 0 <= cid < nc or any(x < 0 or x > 1 for x in xywh):
                    bad_lines += 1
                    continue
                if xywh[2] <= 0 or xywh[3] <= 0:
                    zero_area += 1
                    if len(zero_examples) < 5:
                        zero_examples.append(f'{lab.name}:{line_no}')
                class_counts[names[cid]] += 1
                instances += 1
        if bad_lines:
            fail(f'{split}: {bad_lines} 个空/非法 label 文件或行')
        if zero_area:
            warn(f'{split}: {zero_area} 个零面积框（w/h=0），例如 {zero_examples}；'
                 f'Ultralytics 可读，但建议正式训练前人工核查（本次不修改标签）')
        if deep:
            bad_headers = sum(1 for p in images if not image_magic_ok(p))
            if bad_headers:
                fail(f'{split}: {bad_headers} 张图像文件头与扩展名不匹配')
            else:
                ok(f'{split}: {len(images)} 张图像文件头全部匹配（JPEG/PNG 等）')

        grand_images += len(images)
        grand_labels += len(labels)
        grand_instances += instances
        ok(f'{split}: {len(images)} 图 / {len(labels)} label / {instances} 实例')
        print('        类别分布:', dict(class_counts))

    ok(f'合计: {grand_images} 图 / {grand_labels} label / {grand_instances} 实例')


def check_model(model_path, data_nc, forward=False, device=None):
    import torch

    cfg = load_yaml(model_path)
    model_nc, _ = get_nc(cfg, f'模型 {model_path}')
    ok(f'模型配置: {model_path}')
    ok(f'模型 yaml nc={model_nc}')
    if model_nc != data_nc:
        fail(f'模型 nc={model_nc} 与数据 nc={data_nc} 不一致；请使用对应类别的模型 yaml')

    from ultralytics.nn.tasks import RTDETRDetectionModel

    model = RTDETRDetectionModel(str(model_path), nc=model_nc, verbose=False)
    decoder = model.model[-1]
    decoder_nc = getattr(decoder, 'nc', None)
    ok(f'构建成功: params={sum(p.numel() for p in model.parameters()):,}, '
       f'decoder nc={decoder_nc}, decoder 类别头输出={getattr(getattr(decoder, "enc_score_head", None), "out_features", "?")}')
    if decoder_nc != model_nc:
        fail(f'decoder nc={decoder_nc} 与模型 nc={model_nc} 不一致')

    if not forward:
        return

    if device is None:
        dev = 'cuda:0' if torch.cuda.is_available() else 'cpu'
    elif str(device).isdigit():
        dev = f'cuda:{device}'
    else:
        dev = device
    model.to(dev).eval()
    x = torch.zeros(1, 3, 640, 640, device=dev)
    with torch.no_grad():
        out = model(x)

    def tensor_shapes(obj):
        if torch.is_tensor(obj):
            return [tuple(obj.shape)]
        if isinstance(obj, (tuple, list)):
            shapes = []
            for item in obj:
                shapes.extend(tensor_shapes(item))
            return shapes
        return []

    shapes = tensor_shapes(out)
    ok(f'640 forward 成功: device={dev}, 输出 tensor shapes={shapes}')
    # 本框架 eval 主输出为 (1, 300, nc+4)，其余为辅助/denoising 张量
    main_dim = shapes[0][-1] if shapes and shapes[0] else None
    if main_dim in (model_nc, model_nc + 4):
        ok(f'主输出最后一维={main_dim}（nc={model_nc}，nc+4={model_nc + 4}），类别维一致')
    else:
        fail(f'主输出最后一维={main_dim}，与 nc={model_nc} 不一致')


def check_deps():
    print('=' * 62)
    print('1) Python 与基础依赖')
    print('=' * 62)
    print(f'  python: {sys.version.split()[0]} ({sys.executable})')
    for name in REQUIRED:
        try:
            mod = importlib.import_module(name)
            version = getattr(mod, '__version__', '?')
            ok(f'{name} {version}')
        except Exception as e:
            fail(f'{name} 导入失败: {e}')

    print()
    print('=' * 62)
    print('2) GPU / CUDA')
    print('=' * 62)
    try:
        import torch
        if torch.cuda.is_available():
            ok(f'CUDA 可用，GPU 数量: {torch.cuda.device_count()}，当前设备: {torch.cuda.get_device_name(0)}')
            ok(f'torch {torch.__version__} (built with CUDA {torch.version.cuda})')
        else:
            fail('CUDA 不可用（只能用 CPU 跑，训练会非常慢）')
    except Exception as e:
        fail(f'无法检查 CUDA: {e}')


def main():
    parser = argparse.ArgumentParser(description='RT-DETR 部署/训练前自检')
    parser.add_argument('--model', default=str(DEFAULT_MODEL), help='模型 yaml 路径')
    parser.add_argument('--data', default=str(DEFAULT_DATA), help='数据集 yaml 路径')
    parser.add_argument('--device', default=None, help="forward 设备，如 '0' 或 'cpu'")
    parser.add_argument('--forward', action='store_true', help='做 1x3x640x640 前向测试')
    parser.add_argument('--deep', action='store_true', help='逐图检查 JPEG/PNG 文件头')
    parser.add_argument('--skip-deps', action='store_true', help='跳过依赖/CUDA 检查')
    args = parser.parse_args()

    model_path = resolve_existing(args.model)
    data_path = resolve_existing(args.data)

    if not args.skip_deps:
        check_deps()

    print()
    print('=' * 62)
    print('3) 数据集')
    print('=' * 62)
    try:
        data_cfg = load_yaml(data_path)
        data_nc, _ = get_nc(data_cfg, f'数据 {data_path}')
        check_dataset(data_path, deep=args.deep)
    except Exception:
        print('  [FAIL] 数据集检查失败：')
        traceback.print_exc()
        errors.append('dataset')
        data_nc = None

    print()
    print('=' * 62)
    print('4) 模型构建')
    print('=' * 62)
    try:
        if data_nc is None:
            raise RuntimeError('数据检查失败，跳过模型 nc 对比')
        check_model(model_path, data_nc, forward=args.forward, device=args.device)
    except SystemExit:
        raise
    except Exception:
        print('  [FAIL] 模型检查失败：')
        traceback.print_exc()
        errors.append('model')

    print()
    print('=' * 62)
    if errors:
        print(f'自检发现 {len(errors)} 个问题' + (f'、{len(warnings_list)} 条警告' if warnings_list else ''))
        sys.exit(1)
    if warnings_list:
        print(f'自检通过（{len(warnings_list)} 条警告）')
    else:
        print('自检全部通过')


if __name__ == '__main__':
    main()
