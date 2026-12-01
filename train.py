import argparse
import warnings
from pathlib import Path

import yaml

warnings.filterwarnings('ignore')

from ultralytics import RTDETR

from project_paths import DEFAULT_MODEL_YAML, DATA_YAML, ROOT

# 正式实验统一超参。batch 是本机 RTX 2060 6GB 的实测安全值；
# 换机器后如确需改动 batch，必须五组/两组一致，并同步改这里。
FORMAL_ARGS = {
    'epochs': 220,
    'imgsz': 640,
    'batch': 4,
    'optimizer': 'AdamW',
    'lr0': 1e-4,
    'weight_decay': 1e-4,
    'seed': 0,
    'patience': 0,
    'amp': False,
    'deterministic': True,
    'workers': 1,
    'fraction': 1.0,
}


def build_parser():
    parser = argparse.ArgumentParser(description='训练 RT-DETR 改进模型')
    parser.add_argument('--model', default=None,
                        help='模型 yaml 路径；--formal 时必须显式指定')
    parser.add_argument('--data', default=None,
                        help='数据集 yaml 路径；--formal 时必须显式指定')
    parser.add_argument('--epochs', type=int, default=220)
    parser.add_argument('--batch', type=int, default=4,
                        help='batchsize；本机 6GB 用 4，换机器后需显存实测并全组统一')
    parser.add_argument('--imgsz', type=int, default=640)
    parser.add_argument('--workers', type=int, default=1,
                        help='本机 14GiB/0 swap：用 0 或 1，>2 会因 dataloader 子进程过多触发 oomd')
    parser.add_argument('--device', default=None, help="如 '0'、'0,1'；不填则自动选择")
    parser.add_argument('--name', default='exp', help='输出目录名，位于 runs/train/ 下')
    parser.add_argument('--resume', default=None, help='断点续训的 last.pt 路径')
    # 论文固定超参：显式入口，避免依赖 default.yaml 的隐式默认值
    parser.add_argument('--optimizer', default='AdamW',
                        choices=['SGD', 'Adam', 'Adamax', 'AdamW', 'NAdam', 'RAdam', 'RMSProp', 'auto'])
    parser.add_argument('--lr0', type=float, default=1e-4, help='初始学习率')
    parser.add_argument('--weight-decay', type=float, default=1e-4)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--patience', type=int, default=0, help='0 表示不早停')
    parser.add_argument('--amp', action=argparse.BooleanOptionalAction, default=False,
                        help='默认关闭（RT-DETR AMP 容易 NaN）')
    parser.add_argument('--deterministic', action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument('--fraction', type=float, default=1.0,
                        help='训练集采样比例；本框架仅对分类数据集生效，检测训练不会缩短')
    parser.add_argument('--formal', action='store_true',
                        help='正式实验模式：要求显式 model/data，并强制统一超参')
    parser.add_argument('--dry-run', action='store_true',
                        help='只做路径/nc/模型构建检查，不启动训练')
    return parser


def resolve_local_path(value):
    """把已存在的相对路径转成绝对路径。

    Ultralytics 对 data yaml 的内部相对路径以 settings.datasets_dir 为基准，
    直接传相对 yaml 路径会被错误地拼到 datasets_dir 下；先 resolve 可避免该问题。
    不是本地文件（如 coco8.yaml 这类内置数据集名）时原样返回。
    """
    if value is None:
        return None
    p = Path(value).expanduser()
    return str(p.resolve()) if p.exists() else value


def read_yaml(path):
    return yaml.safe_load(Path(path).read_text(encoding='utf-8'))


def get_nc(cfg, name):
    """从模型/数据 yaml 取类别数，并校验 names 长度。"""
    names = cfg.get('names')
    nc = cfg.get('nc', len(names) if names is not None else None)
    if nc is None:
        raise SystemExit(f'{name}: 缺少 nc/names，无法确定类别数')
    if names is not None and len(names) != int(nc):
        raise SystemExit(f'{name}: nc={nc} 与 names 长度 {len(names)} 不一致')
    return int(nc), names


def check_formal_args(parser, args):
    if args.resume:
        # 续训时 Ultralytics 以 checkpoint 内的 train_args 为准，CLI 超参会被忽略。
        return
    if args.model is None or args.data is None:
        parser.error('--formal 必须显式指定 --model 和 --data')
    diffs = []
    for key, expected in FORMAL_ARGS.items():
        actual = getattr(args, key)
        if actual != expected:
            diffs.append(f'{key}={actual!r}（应为 {expected!r}）')
    if diffs:
        parser.error('--formal 超参不一致：' + '；'.join(diffs))


def check_model_data_nc(model_path, data_path):
    model_cfg = read_yaml(model_path)
    data_cfg = read_yaml(data_path)
    model_nc, _ = get_nc(model_cfg, f'模型 {model_path}')
    data_nc, names = get_nc(data_cfg, f'数据 {data_path}')
    print(f'[train] 模型 nc={model_nc}; 数据 nc={data_nc}; 类别={names}')
    if model_nc != data_nc:
        raise SystemExit(
            f'模型与数据类别数不一致：模型 nc={model_nc}，数据 nc={data_nc}。\n'
            f'EPRI 四分类请用 configs/experiments/method1-epri/models/ 下的 4 类配置；\n'
            f'power-defects 九分类请用 configs/experiments/method1-power-defects/models/ 下的 *-9cls 配置。'
        )
    return model_nc


if __name__ == '__main__':
    parser = build_parser()
    args = parser.parse_args()
    check_formal_args(parser, args)

    args.model = resolve_local_path(args.model)
    args.data = resolve_local_path(args.data)
    args.resume = resolve_local_path(args.resume)

    if args.resume:
        if not Path(args.resume).is_file():
            raise SystemExit(f'--resume 文件不存在：{args.resume}')
        import torch
        ckpt = torch.load(args.resume, map_location='cpu')
        if ckpt.get('epoch', -1) < 0 or ckpt.get('optimizer') is None:
            raise SystemExit(
                f'--resume 不可用：{args.resume} 的 epoch={ckpt.get("epoch")}、'
                f'optimizer={"None" if ckpt.get("optimizer") is None else "有"}。\n'
                f'训练正常结束后 Ultralytics 会 strip_optimizer，last.pt/best.pt 只能验证/推理；'
                f'续训必须使用训练中断、尚未 final_eval 的 last.pt。'
            )
        print(f'[train] resume={args.resume}（epoch={ckpt.get("epoch")}）')
        del ckpt
        # 标准 Ultralytics 续训：从 last.pt 恢复模型、优化器、EMA 与 epoch
        model = RTDETR(args.resume)
    else:
        args.model = args.model or str(DEFAULT_MODEL_YAML)
        args.data = args.data or str(DATA_YAML)
        check_model_data_nc(args.model, args.data)
        print(f'[train] model={args.model}')
        print(f'[train] data={args.data}')
        model = RTDETR(args.model)

    if args.dry_run:
        decoder = model.model.model[-1]
        print(f'[train] dry-run 通过: decoder nc={getattr(decoder, "nc", "?")}, '
              f'params={sum(p.numel() for p in model.model.parameters()):,}')
        print(f'[train] 计划: epochs={args.epochs}, imgsz={args.imgsz}, batch={args.batch}, '
              f'optimizer={args.optimizer}, lr0={args.lr0}, wd={args.weight_decay}, '
              f'seed={args.seed}, amp={args.amp}, deterministic={args.deterministic}, '
              f'workers={args.workers}, name={args.name}')
        raise SystemExit(0)

    # 现版本保存的权重是 fp32（旧版为 fp16，fp16 在 val 时可能出现精度为 0 的问题）
    model.train(
        data=args.data,
        imgsz=args.imgsz,
        epochs=args.epochs,
        batch=args.batch,
        workers=args.workers,
        device=args.device,
        optimizer=args.optimizer,
        lr0=args.lr0,
        weight_decay=args.weight_decay,
        seed=args.seed,
        patience=args.patience,
        amp=args.amp,
        deterministic=args.deterministic,
        fraction=args.fraction,
        project=str(ROOT / 'runs/train'),
        name=args.name,
        resume=args.resume,
    )
