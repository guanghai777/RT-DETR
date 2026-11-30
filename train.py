import argparse
import warnings
from pathlib import Path

warnings.filterwarnings('ignore')

from ultralytics import RTDETR

from project_paths import DEFAULT_MODEL_YAML, DATA_YAML, ROOT


def parse_args():
    parser = argparse.ArgumentParser(description='训练 RT-DETR 改进模型')
    parser.add_argument('--model', default=str(DEFAULT_MODEL_YAML), help='模型 yaml 路径')
    parser.add_argument('--data', default=str(DATA_YAML), help='数据集 yaml 路径')
    parser.add_argument('--epochs', type=int, default=220)
    parser.add_argument('--batch', type=int, default=16, help='batchsize 不建议乱动，4 左右通常效果最好')
    parser.add_argument('--imgsz', type=int, default=640)
    parser.add_argument('--workers', type=int, default=1,
                        help='本机 14GiB/0 swap：用 0 或 1，>2 会因 dataloader 子进程过多触发 oomd')
    parser.add_argument('--device', default=None, help="如 '0'、'0,1'；不填则自动选择")
    parser.add_argument('--name', default='exp', help='输出目录名，位于 runs/train/ 下')
    parser.add_argument('--resume', default=None, help='断点续训的 last.pt 路径')
    # 论文固定超参：显式入口，避免依赖 default.yaml 的隐式默认值
    parser.add_argument('--optimizer', default='AdamW', choices=['SGD', 'Adam', 'Adamax', 'AdamW', 'NAdam', 'RAdam', 'RMSProp', 'auto'])
    parser.add_argument('--lr0', type=float, default=1e-4, help='初始学习率')
    parser.add_argument('--weight-decay', type=float, default=1e-4)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--patience', type=int, default=0, help='0 表示不早停')
    parser.add_argument('--amp', action=argparse.BooleanOptionalAction, default=False,
                        help='默认关闭（RT-DETR AMP 容易 NaN）')
    parser.add_argument('--deterministic', action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument('--fraction', type=float, default=1.0,
                        help='训练集采样比例；本框架仅对分类数据集生效，检测训练不会缩短')
    return parser.parse_args()


def resolve_local_path(value):
    """把已存在的相对路径转成绝对路径。

    Ultralytics 对 data yaml 的内部相对路径以 settings.datasets_dir 为基准，
    直接传相对 yaml 路径会被错误地拼到 datasets_dir 下；先 resolve 可避免该问题。
    不是本地文件（如 coco8.yaml 这类内置数据集名）时原样返回。
    """
    p = Path(value).expanduser()
    return str(p.resolve()) if p.exists() else value


if __name__ == '__main__':
    args = parse_args()
    args.model = resolve_local_path(args.model)
    args.data = resolve_local_path(args.data)
    print(f'[train] model={args.model}')
    print(f'[train] data={args.data}')

    # 现版本保存的权重是 fp32（旧版为 fp16，fp16 在 val 时可能出现精度为 0 的问题）
    model = RTDETR(args.model)
    # model.load('')  # 加载预训练权重时填入权重路径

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
