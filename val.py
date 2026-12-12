import argparse
import os
import warnings
from pathlib import Path

warnings.filterwarnings('ignore')

import numpy as np
import yaml
from prettytable import PrettyTable

from ultralytics import RTDETR
from ultralytics.utils.torch_utils import model_info

from project_paths import DATA_YAML, DEFAULT_WEIGHTS, ROOT

# 论文中的参数量 / 计算量 / FPS 统一以本脚本输出为准。


def get_weight_size(path):
    stats = os.stat(path)
    return f'{stats.st_size / 1024 / 1024:.1f}'


def parse_args():
    parser = argparse.ArgumentParser(description='验证 RT-DETR 模型并输出论文所需指标')
    parser.add_argument('--weights', default=str(DEFAULT_WEIGHTS), help='训练好的权重路径')
    parser.add_argument('--data', default=str(DATA_YAML),
                        help='数据集 yaml 路径；正式实验必须显式指定（EPRI 4 类或 power-defects 9 类）')
    # 以传入 data yaml 为准：insulator.yaml 的 val/test 映射与直觉相反；
    # EPRI_v11_mirror4.yaml 则是 val->valid、test->test，务必显式传 --data。
    parser.add_argument('--split', default='test', choices=['train', 'val', 'test'])
    parser.add_argument('--batch', type=int, default=4)
    parser.add_argument('--imgsz', type=int, default=640)
    parser.add_argument('--workers', type=int, default=1, help='DataLoader workers')
    parser.add_argument('--device', default=None, help="如 '0'、'1' 或 'cpu'")
    parser.add_argument('--name', default='exp', help='输出目录名，位于 runs/val/ 下')
    return parser.parse_args()


def resolve_local_path(value):
    """把已存在的相对路径转成绝对路径；规则同 train.py。"""
    p = Path(value).expanduser()
    return str(p.resolve()) if p.exists() else value


if __name__ == '__main__':
    args = parse_args()
    args.weights = resolve_local_path(args.weights)
    args.data = resolve_local_path(args.data)
    model_path = args.weights

    model = RTDETR(model_path)  # 选择训练好的权重路径

    # 防止把 4 类/9 类权重误配到另一套数据上（类别名顺序不一致同样会报错）
    data_cfg = yaml.safe_load(Path(args.data).read_text(encoding='utf-8'))
    data_names = list(data_cfg['names'].values()) if isinstance(data_cfg.get('names'), dict) else list(data_cfg.get('names', []))
    data_nc = int(data_cfg.get('nc', len(data_names)))
    model_names = list(model.names.values()) if isinstance(model.names, dict) else list(model.names)
    print(f'[val] weights classes={len(model_names)} {model_names}')
    print(f'[val] data    classes={data_nc} {data_names}')
    if len(model_names) != data_nc:
        raise SystemExit(f'权重类别数 {len(model_names)} 与数据 {data_nc} 不一致，拒绝评价')
    if data_names and model_names != data_names:
        raise SystemExit(f'权重类别名与数据类别名不一致：{model_names} vs {data_names}')

    result = model.val(data=args.data,
                       split=args.split,  # split 可以选择 train、val、test
                       imgsz=args.imgsz,
                       batch=args.batch,
                       workers=args.workers,
                       device=args.device,
                       project=str(ROOT / 'runs/val'),
                       name=args.name,
                       )

    if model.task == 'detect':  # 仅目标检测任务适用
        length = result.box.p.size
        class_ids = np.asarray(result.box.ap_class_index, dtype=int)
        if len(class_ids) != length:
            raise RuntimeError('AP class indices and metric rows do not match')
        model_names = result.names
        preprocess_time_per_image = result.speed['preprocess']
        inference_time_per_image = result.speed['inference']
        postprocess_time_per_image = result.speed['postprocess']
        all_time_per_image = preprocess_time_per_image + inference_time_per_image + postprocess_time_per_image

        n_l, n_p, n_g, flops = model_info(model.model)

        print('-' * 20 + '论文上的数据以以下结果为准' + '-' * 20)

        model_info_table = PrettyTable()
        model_info_table.title = 'Model Info'
        model_info_table.field_names = ['GFLOPs', 'Parameters', '前处理时间/一张图', '推理时间/一张图', '后处理时间/一张图',
                                        'FPS(前处理+模型推理+后处理)', 'FPS(推理)', 'Model File Size']
        model_info_table.add_row([f'{flops:.1f}', f'{n_p:,}',
                                  f'{preprocess_time_per_image / 1000:.6f}s', f'{inference_time_per_image / 1000:.6f}s',
                                  f'{postprocess_time_per_image / 1000:.6f}s', f'{1000 / all_time_per_image:.2f}',
                                  f'{1000 / inference_time_per_image:.2f}', f'{get_weight_size(model_path)}MB'])
        print(model_info_table)

        model_metrice_table = PrettyTable()
        model_metrice_table.title = 'Model Metrice'
        model_metrice_table.field_names = ['Class Name', 'Precision', 'Recall', 'F1-Score', 'mAP50', 'mAP75', 'mAP50-95']
        for idx in range(length):
            model_metrice_table.add_row([
                model_names[int(class_ids[idx])],
                f'{result.box.p[idx]:.4f}',
                f'{result.box.r[idx]:.4f}',
                f'{result.box.f1[idx]:.4f}',
                f'{result.box.ap50[idx]:.4f}',
                f'{result.box.all_ap[idx, 5]:.4f}',  # 50 55 60 65 70 75 80 85 90 95
                f'{result.box.ap[idx]:.4f}'
            ])
        model_metrice_table.add_row([
            'all(平均数据)',
            f"{result.results_dict['metrics/precision(B)']:.4f}",
            f"{result.results_dict['metrics/recall(B)']:.4f}",
            f'{np.mean(result.box.f1[:length]):.4f}',
            f"{result.results_dict['metrics/mAP50(B)']:.4f}",
            f'{np.mean(result.box.all_ap[:length, 5]):.4f}',  # 50 55 60 65 70 75 80 85 90 95
            f"{result.results_dict['metrics/mAP50-95(B)']:.4f}"
        ])
        # Defect-only macro AP: explicitly exclude object/normal classes.
        defect_names = {'insulator_stringdrop', 'insulator_breakage', 'insulator_flashover',
                        'broken_disc', 'Glass_Dirty', 'Glass_Loss', 'pollution-flashover',
                        'Polyme_Dirty', 'broken', 'flash', 'flashed', 'damage', 'explosion', 'flashover', 'drop'}
        expected_defects = {int(k) for k, v in (model_names.items() if isinstance(model_names, dict) else enumerate(model_names)) if v in defect_names}
        defect_rows = [i for i, c in enumerate(class_ids) if int(c) in expected_defects]
        missing_defects = expected_defects - set(class_ids.tolist())
        if defect_rows and not missing_defects:
            model_metrice_table.add_row([
                'defect(宏平均)',
                f'{np.mean(result.box.p[defect_rows]):.4f}',
                f'{np.mean(result.box.r[defect_rows]):.4f}',
                f'{np.mean(result.box.f1[defect_rows]):.4f}',
                f'{np.mean(result.box.ap50[defect_rows]):.4f}',
                f'{np.mean(result.box.all_ap[defect_rows, 5]):.4f}',
                f'{np.mean(result.box.ap[defect_rows]):.4f}'
            ])
        elif missing_defects:
            print('缺陷类缺少GT，不报告完整 defect mAP:', [model_names[c] for c in sorted(missing_defects)])
        print(model_metrice_table)

        with open(result.save_dir / 'paper_data.txt', 'w+', errors='ignore', encoding='utf-8') as f:
            f.write(str(model_info_table))
            f.write('\n')
            f.write(str(model_metrice_table))

        print('-' * 20, f'结果已保存至{result.save_dir}/paper_data.txt...', '-' * 20)
