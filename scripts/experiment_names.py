"""实验运行名称的统一生成入口；仅处理字符串，不加载模型或启动任务。"""
import argparse
from datetime import datetime
import re


def make_run_name(experiment_id, dataset_id, batch, location, *, imgsz=640, seed=0,
                  repeat=None, purpose=None):
    """默认 640/seed=0 省略标签，其余固定按 img、s、r、位置排列。"""
    if not re.fullmatch(r'M[1-9]\d*-(?:\d{3}|S[1-9]\d*)', experiment_id):
        raise ValueError('实验 ID 必须采用 M1-000 或 M2-S1 格式，并预先登记到实验清单')
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_-]*', dataset_id):
        raise ValueError('数据集 ID 必须是数据配置 YAML 的文件名（去掉 .yaml），不能含路径')
    if not re.fullmatch(r'(?:local|server|server[1-9]\d*)', location):
        raise ValueError('运行位置必须为 local、server 或 server<N>')
    for label, value, minimum in [('batch', batch, 1), ('imgsz', imgsz, 1), ('seed', seed, 0)]:
        if type(value) is not int or value < minimum:
            raise ValueError(f'{label} 必须是 >= {minimum} 的整数')
    if purpose not in (None, 'smoke', 'probe', 'dry-run'):
        raise ValueError('非正式任务前缀只能为 smoke、probe 或 dry-run')
    parts = [experiment_id, dataset_id, f'b{batch}']
    if imgsz != 640:
        parts.append(f'img{imgsz}')
    if seed != 0:
        parts.append(f's{seed}')
    if repeat is not None:
        if not re.fullmatch(r'\d{8}-\d{6}', repeat):
            raise ValueError('重复运行标识必须为北京时间 YYYYMMDD-HHMMSS')
        datetime.strptime(repeat, '%Y%m%d-%H%M%S')
        parts.append(f'r{repeat}')
    parts.append(location)
    name = '-'.join(parts)
    return f'{purpose}-{name}' if purpose else name


def make_evaluation_name(run_name, checkpoint, split):
    """评价名称复用训练名称；batch 字段始终表示训练 batch。"""
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_-]*', run_name):
        raise ValueError('运行名称不能含路径或空白')
    if checkpoint not in ('best', 'last') and not (
        re.fullmatch(r'epoch\d+', checkpoint) and int(checkpoint[5:]) > 0
    ):
        raise ValueError('权重标识必须为 best、last 或按实际完成轮次命名的 epoch<N>')
    if split not in ('val', 'test'):
        raise ValueError('split 必须为 val 或 test')
    return f'{run_name}-{checkpoint}-{split}'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--id', required=True, dest='experiment_id')
    parser.add_argument('--dataset', required=True, dest='dataset_id')
    parser.add_argument('--batch', required=True, type=int)
    parser.add_argument('--location', required=True)
    parser.add_argument('--imgsz', default=640, type=int)
    parser.add_argument('--seed', default=0, type=int)
    parser.add_argument('--repeat')
    parser.add_argument('--purpose', choices=['smoke', 'probe', 'dry-run'])
    args = parser.parse_args()
    try:
        print(make_run_name(**vars(args)))
    except ValueError as error:
        parser.error(str(error))


if __name__ == '__main__':
    main()
