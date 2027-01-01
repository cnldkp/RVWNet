#!/usr/bin/env python3
"""Render three non-flowchart Haar illustrations in PNG, PDF and SVG.

Default size is a custom 180 mm width, not a certified journal template.
Run with the RVWNet environment. Feature extraction runs only when its
archive is missing, stale, or --refresh-features is supplied.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from matplotlib.ticker import FuncFormatter
import numpy as np
from PIL import Image, ImageDraw
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
BANDS = ('LL', 'LH', 'HL', 'HH')
DEFAULT_CHECKPOINT = ROOT / 'test_output/kitti-full-pre/best_miou_iter_54000.pth'
DEFAULT_FRAME = Path('data/semantickitti/sequences/08/velodyne/000000.bin')


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_haar():
    spec = importlib.util.spec_from_file_location('figure3_haar', ROOT / 'rvwnet/models/backbones/haar_wavelet.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def verify_subbands(original, arrays):
    """Verify the exact plotted coefficients against the repository operator."""
    haar = load_haar()
    tensor = torch.from_numpy(original.copy())[None]
    if tensor.ndim == 3:
        tensor = tensor[:, None]
    with torch.inference_mode():
        expected = haar.HaarDWT2D()(tensor)
        for key, value in zip(BANDS, expected):
            np.testing.assert_array_equal(arrays[key], value.numpy().reshape(arrays[key].shape))
        restored = haar.HaarIDWT2D()(*expected)
        bound = max(float(tensor.abs().max()), 1.) * torch.finfo(tensor.dtype).eps * 8
        torch.testing.assert_close(restored, tensor, atol=bound, rtol=0)
    energy_in = np.square(original.astype(np.float64)).sum()
    energy_out = sum(np.square(arrays[key].astype(np.float64)).sum() for key in BANDS)
    relative_energy_error = abs(energy_in - energy_out) / max(energy_in, 1.)
    if relative_energy_error > 1e-6:
        raise ValueError('Orthonormal Haar energy check failed')
    return {'repository_operator_exact_match': True,
            'max_reconstruction_error': float((restored - tensor).abs().max()),
            'float32_roundoff_bound': bound, 'relative_energy_error': relative_energy_error}


def upper_limit(array):
    maximum = max(float(np.max(np.abs(array))), 1e-6)
    step = 10 ** np.floor(np.log10(maximum)) / 2
    return float(np.ceil(maximum / step) * step)


def render_strips(output_dir, stem, rows, heading, footer, width_mm, dpi, caption, facts):
    # One source pixel and one coefficient occupy the same physical square.
    # Full-resolution maps span the page; four half-resolution maps form 2x2.
    full_shape = rows[0][1].shape
    full_rows = [i for i, row in enumerate(rows) if row[1].shape == full_shape]
    band_rows = [i for i, row in enumerate(rows) if row[1].shape != full_shape]
    if len(band_rows) != 4 or any(rows[i][1].shape != (full_shape[0] // 2, full_shape[1] // 2)
                                  for i in band_rows):
        raise ValueError('Expected four Haar subbands with half the input height and width')
    top_margin_mm = 14 if heading else 4
    bottom_margin_mm = 12 if footer else 2
    height_mm = top_margin_mm + 26 * len(full_rows) + 23 * 2 + bottom_margin_mm
    fig = plt.figure(figsize=(width_mm / 25.4, height_mm / 25.4), facecolor='white')
    full_width = .85 * width_mm
    pixel_mm = full_width / full_shape[1]
    positions = {index: (.055 * width_mm, top_margin_mm + rank * 26) for rank, index in enumerate(full_rows)}
    for rank, index in enumerate(band_rows):
        positions[index] = ((.055 + .465 * (rank % 2)) * width_mm,
                            top_margin_mm + 26 * len(full_rows) + 23 * (rank // 2))
    if heading:
        fig.text(.055, 1 - 3 / height_mm, heading, fontsize=10, va='top')
    scales = []
    for index, (label, array, cmap, vmin, vmax, units) in enumerate(rows):
        left_mm, label_top_mm = positions[index]
        map_width_mm, map_height_mm = array.shape[1] * pixel_mm, array.shape[0] * pixel_mm
        image_top_mm = label_top_mm + 4
        bottom = 1 - (image_top_mm + map_height_mm) / height_mm
        ax = fig.add_axes([left_mm / width_mm, bottom, map_width_mm / width_mm,
                           map_height_mm / height_mm])
        image = ax.imshow(array, cmap=cmap, norm=Normalize(vmin, vmax),
                          interpolation='nearest', aspect='equal')
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_linewidth(.35)
            spine.set_edgecolor('#777777')
        fig.text(left_mm / width_mm, 1 - label_top_mm / height_mm,
                 f'({chr(97+index)}) {label}', fontsize=8.5, va='top')
        fig.text((left_mm + map_width_mm) / width_mm, 1 - label_top_mm / height_mm,
                 f'{array.shape[0]} × {array.shape[1]}', fontsize=8, va='top', ha='right')
        # Horizontal bars remain legible even for a physically short subband.
        bar_width_mm = min(map_width_mm * .65, 55)
        bar_top_mm = image_top_mm + map_height_mm + 1.8
        cax = fig.add_axes([left_mm / width_mm, 1 - (bar_top_mm + 1.2) / height_mm,
                            bar_width_mm / width_mm, 1.2 / height_mm])
        ticks = [vmin, 0, vmax] if vmin < 0 else [vmin, vmax]
        cb = fig.colorbar(image, cax=cax, ticks=ticks, orientation='horizontal')
        cb.ax.xaxis.set_major_formatter(FuncFormatter(lambda x, pos: f'{x:g}'))
        cb.ax.tick_params(labelsize=8, length=1.8, width=.4, pad=1.5)
        cb.outline.set_linewidth(.35)
        fig.text((left_mm + bar_width_mm + 3) / width_mm,
                 1 - (bar_top_mm + .6) / height_mm, units, fontsize=8, va='center')
        clipped = float(np.mean((array < vmin) | (array > vmax)))
        if clipped:
            raise ValueError('Default journal figures must not silently clip coefficients')
        scales.append({'panel': chr(97+index), 'label': label, 'shape': list(array.shape),
                       'cmap': cmap, 'vmin': vmin, 'vmax': vmax,
                       'map_size_mm': [map_width_mm, map_height_mm],
                       'map_bounds_mm': [left_mm, image_top_mm, map_width_mm, map_height_mm],
                       'display_mm_per_source_pixel': pixel_mm,
                       'units': units, 'clipped_fraction': clipped})
    if footer:
        fig.text(.055, 5 / height_mm, footer, fontsize=8, va='bottom', linespacing=1.4)
    output_dir.mkdir(parents=True, exist_ok=True)
    outputs = []
    for ext in ('png', 'pdf', 'svg'):
        path = output_dir / f'{stem}.{ext}'
        fig.savefig(path, dpi=dpi, facecolor='white')
        outputs.append(path)
    plt.close(fig)
    caption_path = output_dir / f'{stem}_caption.md'
    caption_path.write_text(caption + '\n', encoding='utf-8')
    outputs.append(caption_path)
    metadata = dict(facts, size_mm=[width_mm, height_mm], size_profile='custom',
                    dpi=dpi, min_font_pt=8, native_map_aspect_ratio=16,
                    spatial_display='equal physical size per source pixel; half-width and half-height subbands',
                    display_mm_per_source_pixel=pixel_mm,
                    heading_visible=bool(heading), footer_visible=bool(footer),
                    scales=scales, script_sha256=digest(__file__),
                    operator_sha256=digest(ROOT / 'rvwnet/models/backbones/haar_wavelet.py'),
                    versions={'numpy': np.__version__, 'torch': torch.__version__,
                              'matplotlib': matplotlib.__version__},
                    outputs=[{'path': p.name, 'sha256': digest(p)} for p in outputs])
    (output_dir / f'{stem}_build.json').write_text(json.dumps(metadata, indent=2) + '\n')
    return outputs[0]


def create_range(args):
    with np.load(args.range_archive) as archive:
        arrays = {key: archive[key] for key in archive.files}
    source_metadata = args.range_archive.with_name('metadata.json')
    frame_label = 'the provided range image'
    if source_metadata.exists():
        source = json.loads(source_metadata.read_text())
        if source.get('coefficients_sha256') == digest(args.range_archive):
            frame_label = source.get('frame', frame_label)
    validation = verify_subbands(arrays['range_m'], arrays)
    high = upper_limit(np.stack([arrays[key] for key in BANDS[1:]]))
    rows = [('Input range image', arrays['range_m'], 'cividis', 0, upper_limit(arrays['range_m']), 'm'),
            ('LL: local approximation', arrays['LL'], 'cividis', 0, upper_limit(arrays['LL']), 'm')]
    for key, direction in zip(BANDS[1:], ('left–right variation', 'top–bottom variation', 'joint variation')):
        rows.append((f'{key}: {direction}', arrays[key], 'RdBu_r', -high, high, 'm'))
    caption = (
        f'Figure 3. One-level orthonormal Haar decomposition of {frame_label}. '
        '(a) Calibrated 64 × 1024 range image, with empty pixels set '
        'to zero. (b–e) Original 32 × 512 LL, LH, HL and HH coefficients computed by the repository '
        'operator. LL equals twice the local 2 × 2 mean. LH measures left–right changes '
        '(horizontal high-pass), HL measures top–bottom changes (vertical high-pass), and HH '
        'measures joint changes. Maps use square pixels at a common display scale: each '
        'subband has half the displayed width and height of the input. The subbands are '
        'arranged as LL/LH in the upper row and HL/HH in the lower row. Input and LL '
        f'have separate nonnegative scales; the three signed detail maps share ±{high:g} m '
        '(blue: negative; white: zero; red: positive), with no clipping. The normalization is 1/2 '
        'per 2D kernel. Inverse Haar reconstruction recovers the input up to float32 roundoff. '
        'No padding is needed here because both dimensions are even. These are scalar range '
        'coefficients illustrating the transform, not learned feature activations; empty-pixel '
        'boundaries also contribute to detail responses.')
    return render_strips(args.output_dir, 'figure3_A_range', rows,
                         '', '',
                         args.width_mm, args.dpi, caption,
                         {'kind': 'range-domain illustration', 'archive_sha256': digest(args.range_archive),
                          'validation': validation})


def ensure_features(args):
    archive = args.output_dir / 'model_features.npz'
    metadata = args.output_dir / 'model_features_metadata.json'
    stale = args.refresh_features or not archive.exists() or not metadata.exists()
    if not stale:
        saved = json.loads(metadata.read_text())
        stale = (saved['checkpoint_sha256'] != digest(args.checkpoint)
                 or saved['frame_sha256'] != digest(args.frame)
                 or saved['archive_sha256'] != digest(archive)
                 or saved['script_sha256'] != digest(ROOT / 'tools/export_haar_model_features.py')
                 or any(value != digest(ROOT / key) for key, value in saved['source_sha256'].items()))
    if stale:
        from tools.export_haar_model_features import export_features
        export_features(args.checkpoint, args.frame, args.output_dir, args.device)
    return archive, json.loads(metadata.read_text())


def create_features(args):
    path, source = ensure_features(args)
    with np.load(path) as archive:
        arrays = {key: archive[key] for key in archive.files}
    validation = verify_subbands(arrays['projected_features'], arrays)
    # Predetermined rule; do not select each subband independently.
    input_channel = int(arrays['input_features'].var(axis=(1, 2), dtype=np.float64).argmax())
    channel = int(arrays['projected_features'].var(axis=(1, 2), dtype=np.float64).argmax())
    x = arrays['input_features'][input_channel]
    z = arrays['projected_features'][channel]
    selected = {key: arrays[key][channel] for key in BANDS}
    high = upper_limit(np.stack([selected[key] for key in BANDS[1:]]))
    rows = [(f'Input X: channel {input_channel+1} of {arrays["input_features"].shape[0]}',
             x, 'cividis', 0, upper_limit(x), 'a.u.'),
            (f'Projected Z: channel {channel+1} of {arrays["projected_features"].shape[0]}',
             z, 'RdBu_r', -upper_limit(z), upper_limit(z), 'a.u.'),
            (f'LL: projected channel {channel+1}', selected['LL'], 'RdBu_r',
             -upper_limit(selected['LL']), upper_limit(selected['LL']), 'a.u.')]
    for key, direction in zip(BANDS[1:], ('left–right variation', 'top–bottom variation', 'joint variation')):
        rows.append((f'{key}: {direction}', selected[key], 'RdBu_r', -high, high, 'a.u.'))
    caption = (
        'Figure 3. Learned feature projection and its original orthonormal Haar subbands. '
        f'(a) Encoder input to the wavelet module, X ∈ R^{{20×64×1024}}, channel {input_channel+1}. '
        f'(b) Trained 1 × 1 projection Z ∈ R^{{64×64×1024}}, channel {channel+1}. '
        '(c–f) The LL, LH, HL and HH maps of this same projected channel, each 32 × 512. '
        'The displayed X and Z channels are selected separately by maximum spatial variance '
        'over all pixels; channel numbers are one-based. The projection combines all 20 input '
        'channels, so (a) alone does not determine (b). All activations are in arbitrary units. '
        f'The signed detail maps use a common ±{high:g} scale; input, Z and LL use the separate '
        'scales shown. There is no clipping or per-band channel reselection. Maps use square '
        'pixels at a common display scale: each subband has half the displayed width and '
        'height of X and Z, arranged as LL/LH above HL/HH. LH is horizontal high-pass (left–right), HL is vertical '
        'high-pass (top–bottom), and HH captures joint variation. The four original subbands '
        'reconstruct Z up to float32 roundoff, before learned subband updates. '
        f'This is a checkpoint-conditioned feature probe (iteration {source["checkpoint_iteration"]}) '
        f'on KITTI frame {Path(source["frame"]).name} using the current repository KITTI projector and strictly '
        'loaded encoder/projection weights. It stops at the original Haar subbands and does '
        'not run a full segmentation prediction or establish the historical training-code version. '
        'Zero-filled empty input pixels and the learned projection bias can affect responses.')
    return render_strips(args.output_dir, 'figure3_B_features', rows,
                         'Learned features and orthonormal Haar subbands',
                         'Equal display size per source pixel; subbands: half width and half height.\n'
                         'Trained feature probe; same Z channel in all subbands; before updates.',
                         args.width_mm, args.dpi, caption,
                         {'kind': source['kind'], 'archive_sha256': digest(path),
                          'feature_metadata_sha256': digest(args.output_dir / 'model_features_metadata.json'),
                          'input_channel_zero_based': input_channel,
                          'projected_channel_zero_based': channel,
                          'channel_selection': 'maximum spatial variance over all pixels, independently for X and Z',
                          'validation': validation, 'limitations': source['scope_limitation']})


def contact_sheet(paths, output_dir):
    thumbs = []
    for path in paths:
        with Image.open(path) as source:
            image = source.convert('RGB')
            image.thumbnail((900, 1000), Image.Resampling.LANCZOS)
            thumbs.append((path.stem, image.copy()))
    sheet = Image.new('RGB', (930 * len(thumbs), max(im.height for _, im in thumbs) + 70), 'white')
    draw = ImageDraw.Draw(sheet)
    for index, (name, im) in enumerate(thumbs):
        draw.text((index * 930 + 15, 15), name, fill='#222222')
        sheet.paste(im, (index * 930 + 15, 50))
    path = output_dir / 'figure3_comparison.png'
    sheet.save(path)
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--variant', choices=('all', 'range', 'features', 'local'), default='all')
    parser.add_argument('--output-dir', type=Path, default=ROOT / 'visualizations/figure3_comparison')
    parser.add_argument('--range-archive', type=Path,
                        default=ROOT / 'visualizations/kitti08_000000/wavelet_subbands/coefficients.npz')
    parser.add_argument('--checkpoint', type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument('--frame', type=Path, default=DEFAULT_FRAME)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--refresh-features', action='store_true')
    parser.add_argument('--width-mm', type=float, default=180)
    parser.add_argument('--dpi', type=int, default=600)
    args = parser.parse_args()
    if not np.isfinite(args.width_mm) or args.width_mm <= 0 or args.dpi <= 0:
        parser.error('Width and DPI must be positive')
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 8,
                         'pdf.fonttype': 42, 'svg.fonttype': 'none'})
    paths = []
    if args.variant in ('all', 'range'):
        paths.append(create_range(args))
    if args.variant in ('all', 'features'):
        paths.append(create_features(args))
    if args.variant in ('all', 'local'):
        from create_haar_local_figure import create_local
        paths.append(create_local(args.output_dir, args.width_mm, args.dpi)[0])
    if args.variant == 'all':
        paths.append(contact_sheet(paths, args.output_dir))
    for path in paths:
        print(path)


if __name__ == '__main__':
    main()
