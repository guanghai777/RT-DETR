import argparse
import warnings
from datetime import datetime, timedelta
from pathlib import Path

import yaml

warnings.filterwarnings('ignore')

from ultralytics import RTDETR

from project_paths import DEFAULT_MODEL_YAML, DATA_YAML, ROOT

# 正式实验统一超参。batch/workers 属于硬件参数，不在这里硬编码：
# 服务器显存测试后写入 configs/experiments/server.env，7 组必须一致。
FORMAL_ARGS = {
    'epochs': 220,
    'imgsz': 640,
    'optimizer': 'AdamW',
    'lr0': 1e-4,
    'weight_decay': 1e-4,
    'seed': 0,
    'patience': 0,
    'amp': False,
    'deterministic': True,
    'fraction': 1.0,
    'lrf': 1.0,
    'momentum': 0.9,
    'warmup_epochs': 2000,
    'warmup_momentum': 0.8,
    'warmup_bias_lr': 0.1,
    'cos_lr': False,
    'close_mosaic': 0,
}


def _fmt_hms(seconds):
    seconds = max(0, int(seconds))
    hours, rem = divmod(seconds, 3600)
    minutes, secs = divmod(rem, 60)
    return f'{hours}:{minutes:02d}:{secs:02d}'


_ETA_STATE = {'sum': 0.0, 'n': 0, 'last_epoch': None}


def _log_epoch_eta(trainer):
    """在每个 epoch 结束后打印本轮耗时、已用时间、剩余时间和预计完成时间。

    用当前进程内已完成的 epoch 平均耗时估算；续训后不会因为
    train_time_start 重置而把剩余时间算错。
    """
    # final_eval 会对最后一个 epoch 再触发一次 on_fit_epoch_end，这里避免重复打印
    if _ETA_STATE['last_epoch'] == trainer.epoch:
        return
    _ETA_STATE['last_epoch'] = trainer.epoch

    done = trainer.epoch + 1
    total = trainer.epochs
    epoch_time = trainer.epoch_time or 0.0
    if epoch_time > 0:
        _ETA_STATE['sum'] += epoch_time
        _ETA_STATE['n'] += 1
    avg_epoch = _ETA_STATE['sum'] / _ETA_STATE['n'] if _ETA_STATE['n'] else 0.0
    used_est = avg_epoch * done
    remaining = avg_epoch * max(0, total - done)
    eta = datetime.now() + timedelta(seconds=remaining)
    print(
        f'[ETA] epoch {done}/{total} | 本轮 {epoch_time:.1f}s | 平均 {avg_epoch:.1f}s | '
        f'已用约 {_fmt_hms(used_est)} | 剩余约 {_fmt_hms(remaining)} | '
        f'预计完成 {eta:%Y-%m-%d %H:%M:%S}',
        flush=True,
    )


def build_parser():
    parser = argparse.ArgumentParser(description='训练 RT-DETR 改进模型')
    parser.add_argument('--model', default=None,
                        help='模型 yaml 路径；--formal 时必须显式指定')
    parser.add_argument('--data', default=None,
                        help='数据集 yaml 路径；--formal 时必须显式指定')
    parser.add_argument('--epochs', type=int, default=220)
    parser.add_argument('--batch', type=int, default=None,
                        help='batchsize；--formal 时必须显式指定，由服务器显存测试确定并全组统一')
    parser.add_argument('--imgsz', type=int, default=640)
    parser.add_argument('--workers', type=int, default=None,
                        help='dataloader workers；--formal 时必须显式指定（服务器按 CPU/内存测试）')
    parser.add_argument('--device', default=None, help="如 '0'、'0,1'；不填则自动选择")
    parser.add_argument('--name', default='exp', help='输出目录名，位于 runs/train/ 下')
    parser.add_argument('--resume', default=None, help='断点续训的 last.pt 路径')
    # 论文固定超参：显式入口，避免依赖 default.yaml 的隐式默认值
    parser.add_argument('--optimizer', default='AdamW',
                        choices=['SGD', 'Adam', 'Adamax', 'AdamW', 'NAdam', 'RAdam', 'RMSProp', 'auto'])
    parser.add_argument('--lr0', type=float, default=1e-4, help='初始学习率')
    parser.add_argument('--weight-decay', type=float, default=1e-4)
    parser.add_argument('--lrf', type=float, default=1.0, help='最终学习率系数；1.0 表示线性衰减到 lr0')
    parser.add_argument('--momentum', type=float, default=0.9, help='AdamW beta1 / SGD momentum')
    parser.add_argument('--warmup-epochs', type=int, default=2000,
                        help='本框架把它当 warmup 迭代数（不是 epoch 数）')
    parser.add_argument('--warmup-momentum', type=float, default=0.8)
    parser.add_argument('--warmup-bias-lr', type=float, default=0.1,
                        help='显式 AdamW 时框架不会自动置 0（只有 optimizer=auto 才置 0）')
    parser.add_argument('--cos-lr', action=argparse.BooleanOptionalAction, default=False,
                        help='默认 False：线性学习率调度')
    parser.add_argument('--close-mosaic', type=int, default=0)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--patience', type=int, default=0, help='0 表示不早停')
    parser.add_argument('--val-period', type=int, default=1,
                        help='每 N 轮验证一次并更新 best.pt；最终轮总是验证')
    parser.add_argument('--save-period', type=int, default=20,
                        help='140轮及以前每N轮保存（默认20），之后每5轮保存；-1表示关闭')
    parser.add_argument('--amp', action=argparse.BooleanOptionalAction, default=False,
                        help='默认关闭（RT-DETR AMP 容易 NaN）')
    parser.add_argument('--deterministic', action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument('--fraction', type=float, default=1.0,
                        help='训练集采样比例；本框架仅对分类数据集生效，检测训练不会缩短')
    parser.add_argument('--formal', action='store_true',
                        help='正式实验模式：要求显式 model/data/batch/workers，并强制固定超参')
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
    if args.batch is None or args.workers is None:
        parser.error('--formal 必须显式指定 --batch 和 --workers；'
                     '请先在目标服务器做显存/内存测试，再把统一值写入 configs/experiments/server.env')
    if args.batch <= 0 or args.workers < 0:
        parser.error('--batch 必须 >0，--workers 必须 >=0')
    expected_args = FORMAL_ARGS.copy()
    # Only the separately authorized S4/S5 manifest controls its epoch budget.
    # Existing formal experiments retain FORMAL_ARGS unchanged.
    manifest_path = ROOT / 'configs/experiments/method2-insulator-4cls-no-glassdirty/experiments-s4-s5.yaml'
    if manifest_path.is_file():
        manifest = read_yaml(manifest_path)
        models = {(ROOT / item['model']).resolve() for item in manifest['experiments']}
        if (Path(args.model).resolve() in models and
                Path(args.data).resolve() == (ROOT / manifest['dataset']['yaml']).resolve()):
            epochs = manifest['training']['epochs']
            if type(epochs) is not int or epochs <= 0:
                parser.error('S4/S5 manifest training.epochs must be a positive integer')
            expected_args['epochs'] = epochs
    diffs = []
    for key, expected in expected_args.items():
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
    if args.formal:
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
        ckpt_args = ckpt.get('train_args', {})
        if args.batch is None:
            args.batch = ckpt_args.get('batch', 4)
        if args.workers is None:
            args.workers = ckpt_args.get('workers', 1)
        print(f'[train] resume={args.resume}（epoch={ckpt.get("epoch")}）')
        del ckpt
        # 标准 Ultralytics 续训：从 last.pt 恢复模型、优化器、EMA 与 epoch
        model = RTDETR(args.resume)
    else:
        args.model = args.model or str(DEFAULT_MODEL_YAML)
        args.data = args.data or str(DATA_YAML)
        args.batch = args.batch or 4
        args.workers = args.workers if args.workers is not None else 1
        check_model_data_nc(args.model, args.data)
        print(f'[train] model={args.model}')
        print(f'[train] data={args.data}')
        model = RTDETR(args.model)

    # 每个 epoch 结束后打印本轮耗时与剩余 ETA（写入训练日志）
    model.add_callback('on_fit_epoch_end', _log_epoch_eta)
    _ETA_STATE.update({'sum': 0.0, 'n': 0, 'last_epoch': None})

    if args.dry_run:
        decoder = model.model.model[-1]
        print(f'[train] dry-run 通过: decoder nc={getattr(decoder, "nc", "?")}, '
              f'params={sum(p.numel() for p in model.model.parameters()):,}')
        print(f'[train] 计划: epochs={args.epochs}, imgsz={args.imgsz}, batch={args.batch}, '
              f'optimizer={args.optimizer}, lr0={args.lr0}, wd={args.weight_decay}, '
              f'lrf={args.lrf}, momentum={args.momentum}, warmup={args.warmup_epochs} iters, '
              f'warmup_bias_lr={args.warmup_bias_lr}, cos_lr={args.cos_lr}, close_mosaic={args.close_mosaic}, '
              f'val_period={args.val_period}, save_period={args.save_period}, seed={args.seed}, amp={args.amp}, '
              f'deterministic={args.deterministic}, workers={args.workers}, name={args.name}')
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
        lrf=args.lrf,
        momentum=args.momentum,
        weight_decay=args.weight_decay,
        warmup_epochs=args.warmup_epochs,
        warmup_momentum=args.warmup_momentum,
        warmup_bias_lr=args.warmup_bias_lr,
        cos_lr=args.cos_lr,
        close_mosaic=args.close_mosaic,
        save_period=args.save_period,
        seed=args.seed,
        patience=args.patience,
        val_period=args.val_period,
        amp=args.amp,
        deterministic=args.deterministic,
        fraction=args.fraction,
        project=str(ROOT / 'runs/train'),
        name=args.name,
        resume=args.resume,
    )
