#!/usr/bin/env python3
"""Render the distance re-evaluation table from its exact summary.csv values."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
import textwrap

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt


MODELS = ['baseline', 'MAWR-only', 'AWC-only', 'RVWNet (ours)']
ORIGINAL = [
    [69.9, 70.7, 71.0, 71.7],
    [63.7, 62.6, 62.8, 63.7],
    [58.9, 58.4, 59.5, 59.4],
    [52.9, 51.3, 53.3, 53.1],
    [46.1, 43.5, 46.4, 46.2],
]


def render(result_dir):
    result_dir = Path(result_dir)
    with (result_dir / 'summary.csv').open() as handle:
        summary = list(csv.DictReader(handle))
    manifest = json.loads((result_dir / 'run_manifest.json').read_text())
    rows = summary[:5]
    plt.rcParams.update({'font.family': 'serif', 'font.serif': ['DejaVu Serif'],
                         'font.size': 10, 'pdf.fonttype': 42, 'ps.fonttype': 42})
    # Custom 190.5 x 66 mm layout; no claim of a particular venue specification.
    fig = plt.figure(figsize=(7.5, 2.6), facecolor='white')
    fig.text(0.025, 0.95, 'Table 5', ha='left', va='top', weight='bold', fontsize=11)
    caption = (
        'Segmentation performance of module configurations across horizontal distance intervals '
        'on the SemanticKITTI validation set (sequence 08; 4,071 frames; mIoU, %). '
        'Distance is the horizontal distance to the sensor. MAWR-only and AWC-only enable '
        'the corresponding module. Delta mIoU is RVWNet minus baseline in percentage points.')
    fig.text(0.025, 0.865, '\n'.join(textwrap.wrap(caption, width=114)),
             ha='left', va='top', fontsize=9, linespacing=1.25)
    ax = fig.add_axes([0.025, 0.13, 0.95, 0.47])
    ax.axis('off')
    columns = ['Distance interval', 'baseline', 'MAWR-only', 'AWC-only',
               'RVWNet (ours)', r'$\Delta$mIoU']
    values = [[row['distance_interval']] + [f'{float(row[m]):.1f}' for m in MODELS]
              + [f"{float(row['delta_miou_pp']):+.1f}"] for row in rows]
    table = ax.table(cellText=values, colLabels=columns,
                     colWidths=[0.20, 0.14, 0.165, 0.165, 0.20, 0.13],
                     bbox=[0, 0, 1, 1], cellLoc='center', colLoc='center')
    table.auto_set_font_size(False)
    table.set_fontsize(9)
    for (r, c), cell in table.get_celld().items():
        cell.visible_edges = ''
        cell.PAD = 0.018
        if c == 0:
            cell.get_text().set_ha('left')
        if r == 0:
            cell.visible_edges = 'TB'
            cell.set_linewidth(0.75)
        if r == 5:
            cell.visible_edges = 'B'
            cell.set_linewidth(0.9)
    fig.text(0.025, 0.055, 'Pooled confusion matrices; 19 foreground classes. '
             'Differences use unrounded scores. No significance test is implied.',
             ha='left', va='bottom', fontsize=7.5)
    for suffix in ('png', 'pdf'):
        fig.savefig(result_dir / f'table5.{suffix}', dpi=300, facecolor='white')
    plt.close(fig)

    comparison = []
    for b, row in enumerate(rows):
        for m, model in enumerate(MODELS):
            value = float(row[model])
            comparison.append(dict(distance_interval=row['distance_interval'],
                                   model=model, original_image_percent=ORIGINAL[b][m],
                                   recomputed_percent=value,
                                   difference_pp=value-ORIGINAL[b][m]))
    matching_full_variants = [name for name in manifest['models']
                              if all(f'{float(row[name]):.1f}' == f'{ORIGINAL[b][3]:.1f}'
                                     for b, row in enumerate(rows))]
    original_note = ('按一位小数比较，原图 RVWNet 一列的五个数值全部与 `'
                     + '`, `'.join(matching_full_variants)
                     + '` 相同；本次主表按用户确认使用 `baseline_full/labeles`。'
                     '这提示原表可能使用了另一套完整模型预测，但不能仅凭数值确认来源。'
                     if matching_full_variants else
                     '没有任一现有完整模型预测在五个区间的一位小数结果上与原图完全一致。')
    with (result_dir / 'comparison_to_original.csv').open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(comparison[0]))
        writer.writeheader()
        writer.writerows(comparison)
    counts = ['| 距离区间 | 总点数 | 有效真值点数 |', '|---|---:|---:|']
    for row in summary:
        counts.append(f"| {row['distance_interval']} | {int(row['all_points']):,} | "
                      f"{int(row['valid_gt_points']):,} |")
    deltas = '、'.join(f"{float(r['delta_miou_pp']):+.2f}" for r in rows)
    points = int(summary[-1]['all_points'])
    valid = int(summary[-1]['valid_gt_points'])
    mapping = '\n'.join(f"- `{name}` → `{folder}`" for name, folder in manifest['models'].items())
    absent = [f"{row['distance_interval']}: {model}"
              for row in rows for model in MODELS
              if int(row[model + '_classes_with_union']) < 19]
    absent_text = ('所有主表单元格均有 19 个 union>0 的类别，两种策略一致。' if not absent else
                   '以下单元格有零 union 类别，具体纳入类别数见 summary.csv：' + '；'.join(absent) + '。')
    supplemental = [name for name in manifest['models'] if name not in MODELS]
    extra = ['| 距离区间 | ' + ' | '.join(supplemental) + ' |',
             '|---|' + '---:|' * len(supplemental)] if supplemental else []
    for row in rows if supplemental else []:
        extra.append('| ' + row['distance_interval'] + ' | ' +
                     ' | '.join(f'{float(row[name]):.3f}' for name in supplemental) + ' |')
    report = f'''# SemanticKITTI 距离分段实验重算

使用用户指定的 `baseline_full/labeles` 作为 RVWNet，重新评测 sequence 08 全部 {manifest['frames']:,} 帧。
共读取 {points:,} 个点，其中有效真值 {valid:,} 个。全部数值从现有预测重新计算。

{(result_dir / 'table5.md').read_text()}

## 评测口径

- 距离为水平距离 `sqrt(x²+y²)`，使用 float64 平方距离与平方边界比较；左闭右开，50 米点不进入主表。
- 每个区间先对整个序列累加混淆矩阵，再算逐类 IoU 和 mIoU。不是逐帧 mIoU 的平均。
- 真值使用小端 uint32，取低 16 位并按项目 labels_map 映射；合并 moving 类。
- 预测已经是训练 ID 0–19，直接使用，不能再次当作原始 ID 映射。
- 仅排除真值 ignore=19 的点。有效真值上的 ignore 预测仍计入对应类别 FN。
- mIoU 按项目 `np.nanmean` 口径计算，union=0 的类别不纳入均值；同时提供补零后除以 19 的诊断值。{absent_text}
- ΔmIoU 先用未舍入的百分数相减，再显示一位小数，单位为百分点。

## 预测来源

{mapping}

两套 supplementary 预测分别保留，主表来源在计算前由用户指定，没有根据结果选择模型。
预测目录未提供可核查的 checkpoint、训练 seed、配置或导出日志，所以这里复现的是预测结果评测，不能宣称复现训练。
主表中的方法名沿用用户给定表格，目录名本身不能独立证明模块配置。

## 点数

{chr(10).join(counts)}

## 结果解释与原图差异

五个距离段 RVWNet 相对 baseline 的差值依次为 {deltas} 个百分点。
原图的 20 个 mIoU 数字已逐项转录到 `comparison_to_original.csv`，与此次结果并列比较；原图数字没有用于计算或调参。
{original_note}
本次只报告这些固定预测在一个验证序列上的描述性差异，没有多训练 seed、独立序列重复或预设的显著性检验，不能据此声称统计显著或建立组件作用机制。
应以重算数值重写原文中的具体比较；不能直接保留原图“远距离均持平或改善”等描述。

## 补充预测

{chr(10).join(extra)}

## 文件与复跑

- `table5.png`、`table5.pdf`、`table5.tex`：可查看或用于排版的表格。
- `summary.csv`：所有模型/区间的全精度 mIoU、类别数、ignore 预测点数、点数。
- `per_class_iou.csv`：逐类 TP、FP、FN、union、真值点数与 IoU。
- `confusion_matrices.npz`：汇总混淆矩阵，形状 model×interval×20×20；行真值，列预测。
- `per_frame_confusion.npz`：逐帧混淆矩阵，可重新汇总；包含所有模型、区间、帧号、点数。
- `per_frame_metrics.csv`：逐帧诊断；不能将其直接平均当作主表。
- `input_manifest.csv`：每个实际读取输入文件的路径、字节数与 SHA-256。
- `run_manifest.json`：评测时间、环境、参数、标签映射和工件哈希。
- `evaluator_snapshot.py`、`dataset_config_snapshot.py`：本次使用的评测器及映射配置快照。
- `verification.json`：独立重算和抽样输入交叉检查。

```bash
python tools/evaluate_semantickitti_distance.py \\
  --data-root pre_labels/kitti_data --sequence 08 --include-alternatives \\
  --output-dir results/semantickitti_distance_rerun
python tools/render_semantickitti_distance.py \\
  --result-dir results/semantickitti_distance_rerun
python tools/verify_semantickitti_distance.py \\
  --result-dir results/semantickitti_distance_rerun
```

原始数据和已有预测文件均未改写；运行环境记录见 run_manifest.json。
'''
    (result_dir / 'README.md').write_text(report, encoding='utf-8')
    paragraph = (
        f"We evaluated the exported predictions on all {manifest['frames']:,} frames "
        f"of the SemanticKITTI validation sequence {manifest['sequence']}, "
        'partitioning points by horizontal distance to the sensor. ')
    for row in rows:
        interval = row['distance_interval'].replace(')m', ') m')
        paragraph += (
            f"In {interval}, RVWNet records {float(row['RVWNet (ours)']):.1f}% mIoU "
            f"(baseline, {float(row['baseline']):.1f}%; "
            f"MAWR-only, {float(row['MAWR-only']):.1f}%; "
            f"AWC-only, {float(row['AWC-only']):.1f}%), "
            f"a difference of {float(row['delta_miou_pp']):+.1f} percentage points "
            'relative to the baseline. ')
    paragraph += ('Differences were computed before rounding. These are descriptive '
                  'results for the evaluated predictions; statistical significance '
                  'was not assessed.\n')
    (result_dir / 'table5_paragraph_en.txt').write_text(paragraph, encoding='utf-8')
    (result_dir / 'render_snapshot.py').write_bytes(Path(__file__).read_bytes())
    build = dict(engine='matplotlib', version=matplotlib.__version__,
                 figure_id='Table 5', specification='custom 190.5 x 66.04 mm; 300 dpi PNG; vector PDF',
                 source='summary.csv', source_sha256=hashlib.sha256((result_dir / 'summary.csv').read_bytes()).hexdigest(),
                 stat='identity; one decimal; delta from unrounded scores',
                 uncertainty='not estimated; descriptive evaluation of fixed predictions',
                 palette='black text and rules on white; no color encoding',
                 outputs=[dict(path=f'table5.{suffix}', sha256=hashlib.sha256(
                     (result_dir / f'table5.{suffix}').read_bytes()).hexdigest()) for suffix in ('png', 'pdf')],
                 pixel_review_done=False)
    (result_dir / 'table5_build.json').write_text(json.dumps(build, indent=2) + '\n')
    print('Rendered table5.png, table5.pdf, comparison_to_original.csv and README.md')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--result-dir', type=Path, required=True)
    render(parser.parse_args().result_dir)
