#!/usr/bin/env python3
"""Create a data-backed, paper-ready SemanticKITTI module principle figure.

The figure combines ground-truth label projections with the implemented RVWNet
feature path.  Ground-truth panels are evidence of scene geometry, not model
predictions or accuracy measurements.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, Iterable, Tuple

import numpy as np

if __package__:
    from tools.visualize_semantickitti_frame import (
        DEFAULT_HEIGHT,
        DEFAULT_WIDTH,
        project_points,
    )
else:
    from visualize_semantickitti_frame import (
        DEFAULT_HEIGHT,
        DEFAULT_WIDTH,
        project_points,
    )


CLASS_IDS = {
    'road': 8,
    'sidewalk': 10,
    'building': 12,
    'fence': 13,
}
CLASS_LABELS = {
    'road': 'Road',
    'sidewalk': 'Sidewalk',
    'building': 'Building',
    'fence': 'Fence',
}
CLASS_COLORS = {
    'road': '#0072B2',       # Okabe-Ito blue
    'sidewalk': '#E69F00',   # Okabe-Ito orange
    'building': '#009E73',   # Okabe-Ito green
    'fence': '#D55E00',      # Okabe-Ito vermilion
}
BACKGROUND_COLOR = '#EEF1F2'
IGNORE_ID = 19


def project_semantic_labels(
        points: np.ndarray,
        labels: np.ndarray,
        height: int = DEFAULT_HEIGHT,
        width: int = DEFAULT_WIDTH) -> np.ndarray:
    """Rasterize point labels, resolving collisions by nearest-point depth."""
    points = np.asarray(points, dtype=np.float32)
    labels = np.asarray(labels, dtype=np.int64).reshape(-1)
    if points.ndim != 2 or points.shape[1] < 3:
        raise ValueError('points must have shape (N, >=3)')
    if points.shape[0] != labels.shape[0]:
        raise ValueError('points and labels must have the same length')
    rows, cols = project_points(points, width=width)
    distances = np.linalg.norm(points[:, :3], axis=1)
    # Assign far points first so the nearest point wins each projected cell.
    order = np.argsort(distances)[::-1]
    flat = rows[order] * width + cols[order]
    raster = np.full(height * width, IGNORE_ID, dtype=np.int64)
    raster[flat] = labels[order]
    return raster.reshape(height, width)


def _load_frame(data_root: Path, sequence: str, frame: str) -> Tuple[np.ndarray, np.ndarray]:
    points_path = data_root / 'sequences' / sequence / 'velodyne' / f'{frame}.bin'
    labels_path = data_root / 'sequences' / sequence / 'labels' / f'{frame}.label'
    if not points_path.is_file():
        raise FileNotFoundError(points_path)
    if not labels_path.is_file():
        raise FileNotFoundError(labels_path)
    points = np.fromfile(points_path, dtype=np.float32)
    if points.size == 0 or points.size % 4:
        raise ValueError(f'{points_path} is empty or not XYZI')
    points = points.reshape(-1, 4)
    raw_labels = np.fromfile(labels_path, dtype=np.uint32)
    if raw_labels.size != points.shape[0]:
        raise ValueError(f'{labels_path} has {raw_labels.size} labels for {points.shape[0]} points')
    # SemanticKITTI stores semantic id in the low 16 bits; map to this repo's
    # 20-class labels, including lane marking as road.
    raw_labels = raw_labels & 0xFFFF
    mapped = np.full(raw_labels.shape, IGNORE_ID, dtype=np.int64)
    raw_to_class = {40: 8, 48: 10, 50: 12, 51: 13, 60: 8}
    for raw_id, class_id in raw_to_class.items():
        mapped[raw_labels == raw_id] = class_id
    return points, mapped


def _render_gt_projection(
        rasters: Dict[str, np.ndarray], output_path: Path) -> None:
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap
    from matplotlib.patches import Patch

    frames = list(rasters)
    cmap = ListedColormap([BACKGROUND_COLOR] + [CLASS_COLORS[name] for name in CLASS_IDS])
    encoded = []
    for frame in frames:
        raster = rasters[frame]
        image = np.zeros(raster.shape, dtype=np.int64)
        image[raster == CLASS_IDS['road']] = 1
        image[raster == CLASS_IDS['sidewalk']] = 2
        image[raster == CLASS_IDS['building']] = 3
        image[raster == CLASS_IDS['fence']] = 4
        encoded.append(image)

    fig, axes = plt.subplots(len(frames), 1, figsize=(12, 4.9), squeeze=False)
    fig.patch.set_facecolor('white')
    for axis, frame, image in zip(axes[:, 0], frames, encoded):
        axis.imshow(image, cmap=cmap, interpolation='nearest', aspect='auto', vmin=0, vmax=4)
        axis.set_ylabel(frame, rotation=0, labelpad=30, va='center', fontsize=10)
        axis.set_xticks([])
        axis.set_yticks([])
        axis.set_xlim(0, DEFAULT_WIDTH)
    axes[-1, 0].set_xlabel('Projection column / azimuth bin (1024)', fontsize=10)
    handles = [Patch(facecolor=CLASS_COLORS[name], edgecolor='none', label=CLASS_LABELS[name])
               for name in CLASS_IDS]
    fig.legend(handles=handles, loc='upper center', ncol=4, frameon=False,
               bbox_to_anchor=(0.5, 0.94), fontsize=10)
    fig.suptitle('SemanticKITTI ground-truth label projection (four target classes)', y=0.99,
                 fontsize=13, fontweight='bold')
    fig.tight_layout(rect=(0.04, 0.04, 0.99, 0.88), h_pad=0.45)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=220, facecolor='white')
    plt.close(fig)


def _svg_text(x: int, y: int, text: str, cls: str = 'body') -> str:
    escaped = (text.replace('&', '&amp;').replace('<', '&lt;').replace('>', '&gt;'))
    return f'<text x="{x}" y="{y}" class="{cls}">{escaped}</text>'


def _write_svg(
        output_path: Path,
        gt_image_name: str,
        stats: Dict[str, Dict[str, Dict[str, int]]]) -> None:
    rows = []
    for frame, values in stats.items():
        point_text = ' / '.join(str(values['points'][name]) for name in CLASS_IDS)
        pixel_text = ' / '.join(str(values['projected_pixels'][name]) for name in CLASS_IDS)
        rows.append((frame, point_text, pixel_text))

    svg = [
        '<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" width="1800" height="1120" viewBox="0 0 1800 1120">',
        '<defs><marker id="arrow" markerWidth="11" markerHeight="11" refX="9" refY="5.5" orient="auto"><path d="M0,0 L11,5.5 L0,11 Z" fill="#314047"/></marker>',
        '<style>text{font-family:"Noto Sans CJK SC","Microsoft YaHei",sans-serif;fill:#17252b}.title{font-size:36px;font-weight:700}.subtitle{font-size:20px;fill:#526168}.section{font-size:26px;font-weight:700}.head{font-size:22px;font-weight:700}.body{font-size:19px}.small{font-size:16px;fill:#526168}.tiny{font-size:15px;fill:#526168}.box{stroke-width:2;rx:14}.arrow{stroke:#314047;stroke-width:3;fill:none;marker-end:url(#arrow)}.thin{stroke:#9daab0;stroke-width:1.5}.dash{stroke:#687980;stroke-width:2;stroke-dasharray:8 8;fill:none}</style></defs>',
        '<rect width="1800" height="1120" fill="#F7F9F9"/>',
        _svg_text(65, 62, '道路 / 人行道 / 围栏 / 建筑：共享特征驱动的 LiDAR 语义分割原理', 'title'),
        _svg_text(65, 96, '数据证据展示真实场景形态；网络机制依据 RVWNet SemanticKITTI wavelet 配置绘制', 'subtitle'),
        _svg_text(65, 145, 'A 真实标签投影：四类目标在 range image 中的几何形态', 'section'),
        f'<rect x="65" y="170" width="820" height="315" fill="#FFFFFF" stroke="#CDD7DA" class="box"/><image x="90" y="208" width="770" height="245" preserveAspectRatio="none" href="{gt_image_name}" xlink:href="{gt_image_name}"/>',
        _svg_text(90, 475, '颜色：蓝=道路，橙=人行道，绿=建筑，红=围栏；灰色为其他/未标注。', 'small'),
        _svg_text(915, 184, '三帧统计（点数 / 投影像素）', 'head'),
        _svg_text(915, 214, '顺序：road / sidewalk / building / fence', 'small'),
        '<rect x="915" y="230" width="810" height="220" fill="#EDF3F4" stroke="#CDD7DA" class="box"/>',
        '<line x1="915" y1="270" x2="1725" y2="270" class="thin"/>',
        _svg_text(940, 258, '帧', 'small'), _svg_text(1005, 258, '点级 GT', 'small'), _svg_text(1440, 258, '投影后非空像素', 'small'),
    ]
    y = 304
    for frame, point_text, pixel_text in rows:
        svg.extend([_svg_text(940, y, frame, 'body'), _svg_text(1005, y, point_text, 'tiny'), _svg_text(1440, y, pixel_text, 'tiny')])
        y += 48
    svg.extend([
        _svg_text(915, 478, 'GT 只说明场景几何与类别共现，不是模型预测结果。', 'small'),
        _svg_text(65, 535, 'B 网络作用链：从观测几何到共享语义 head', 'section'),
        '<rect x="65" y="565" width="1670" height="260" fill="#FFFFFF" stroke="#CDD7DA" class="box"/>',
        '<rect x="95" y="620" width="210" height="125" fill="#D8EDF0" stroke="#31849A" class="box"/>',
        _svg_text(120, 653, 'LiDAR range', 'head'), _svg_text(120, 682, '+ occupancy', 'body'), _svg_text(120, 713, '投影几何 / 空洞位置', 'small'),
        '<path d="M305 682 H350" class="arrow"/>',
        '<rect x="365" y="620" width="250" height="125" fill="#E5E5FA" stroke="#7772B8" class="box"/>',
        _svg_text(390, 653, '占用感知 Haar', 'head'), _svg_text(390, 682, 'LL + LH/HL/HH', 'body'), _svg_text(390, 713, '平面 / 边缘残差', 'small'),
        '<path d="M615 682 H660" class="arrow"/>',
        '<rect x="675" y="620" width="250" height="125" fill="#F9E7C9" stroke="#C58A34" class="box"/>',
        _svg_text(700, 653, '像素 ↔ 点融合', 'head'), _svg_text(700, 682, 'pixel2point → point2frustum', 'small'), _svg_text(700, 713, '共享空间表征', 'small'),
        '<path d="M925 682 H970" class="arrow"/>',
        '<rect x="985" y="620" width="270" height="125" fill="#E5E5FA" stroke="#7772B8" class="box"/>',
        _svg_text(1010, 653, '各向异性小波 ×4', 'head'), _svg_text(1010, 682, '水平 / 垂直多尺度', 'body'), _svg_text(1010, 713, '细线、边界、大片面', 'small'),
        '<path d="M1255 682 H1300" class="arrow"/>',
        '<rect x="1315" y="620" width="185" height="125" fill="#DCEFDc" stroke="#5B9A62" class="box"/>',
        _svg_text(1340, 653, '共享 head', 'head'), _svg_text(1340, 682, '20 类 logits', 'body'), _svg_text(1340, 713, 'main + aux heads', 'small'),
        '<path d="M1500 682 H1545" class="arrow"/>',
        '<rect x="1560" y="600" width="145" height="165" fill="#FFF3E3" stroke="#D5A04D" class="box"/>',
        _svg_text(1580, 632, '四类输出', 'head'), _svg_text(1580, 666, '道路 8', 'body'), _svg_text(1580, 694, '人行道 10', 'body'), _svg_text(1580, 722, '建筑 12', 'body'), _svg_text(1580, 750, '围栏 13', 'body'),
        _svg_text(95, 798, '当前配置：wavelet_refine 与 stage 1–4 anisotropic wavelet 开启；frequency / stem Mamba / post-wavelet Mamba 关闭。', 'small'),
        _svg_text(65, 875, 'C 为什么这些模块有助于四类边界', 'section'),
        '<rect x="65" y="900" width="1670" height="145" fill="#FFFFFF" stroke="#CDD7DA" class="box"/>',
        '<circle cx="105" cy="940" r="9" fill="#0072B2"/>', _svg_text(125, 946, '道路 / 人行道', 'head'), _svg_text(125, 977, '低频连续地面 + 路缘高频边界；occupancy 限制空洞传播。', 'body'),
        '<circle cx="690" cy="940" r="9" fill="#D55E00"/>', _svg_text(710, 946, '围栏', 'head'), _svg_text(710, 977, '稀疏重复细杆 / 网格形成高频和方向性响应。', 'body'),
        '<circle cx="1165" cy="940" r="9" fill="#009E73"/>', _svg_text(1185, 946, '建筑', 'head'), _svg_text(1185, 977, '大尺度连续立面由低频上下文与垂直边缘共同描述。', 'body'),
        _svg_text(95, 1018, '训练监督：点级 GT 通过主 / 辅助头的 CE、Lovasz 与 boundary loss 约束类别和边界。', 'body'),
        _svg_text(65, 1080, '图注边界：该图解释“输入几何 → 模块表征 → 共享分类”的机制；准确率、IoU 或类别专属贡献须由 checkpoint 预测与 GT 的独立评测支持。', 'small'),
        '</svg>',
    ])
    output_path.write_text(''.join(svg), encoding='utf-8')


def build_outputs(data_root: Path, sequence: str, frames: Iterable[str], output_dir: Path) -> Dict[str, Path]:
    rasters = {}
    stats = {}
    for frame in frames:
        points, labels = _load_frame(data_root, sequence, frame)
        raster = project_semantic_labels(points, labels)
        rasters[frame] = raster
        stats[frame] = {
            'points': {name: int((labels == class_id).sum()) for name, class_id in CLASS_IDS.items()},
            'projected_pixels': {name: int((raster == class_id).sum()) for name, class_id in CLASS_IDS.items()},
        }
    output_dir.mkdir(parents=True, exist_ok=True)
    gt_image = output_dir / 'four_class_gt_projection.png'
    _render_gt_projection(rasters, gt_image)
    stats_path = output_dir / 'four_class_gt_stats.json'
    stats_path.write_text(json.dumps(stats, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    svg_path = output_dir / 'four_class_module_principle.svg'
    _write_svg(svg_path, gt_image.name, stats)
    return {'gt_image': gt_image, 'stats': stats_path, 'svg': svg_path}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-root', type=Path, default=Path('data/semantickitti'))
    parser.add_argument('--sequence', default='08')
    parser.add_argument('--frames', nargs='+', default=['000389', '002362', '003249'])
    parser.add_argument('--output-dir', type=Path, default=Path('visualizations/kitti08_selected'))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    outputs = build_outputs(args.data_root, args.sequence, args.frames, args.output_dir)
    for name, path in outputs.items():
        print(f'{name}: {path}')


if __name__ == '__main__':
    main()
