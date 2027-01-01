#!/usr/bin/env python3
"""Generate a journal-style local Haar explanation, without flowchart elements."""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]


def create_local(output_dir, width_mm=180, dpi=600):
    spec = importlib.util.spec_from_file_location('figure3_haar', ROOT / 'rvwnet/models/backbones/haar_wavelet.py')
    haar = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(haar)
    patterns = np.array([[[1, 1], [1, 1]], [[1, -1], [1, -1]],
                         [[1, 1], [-1, -1]], [[1, -1], [-1, 1]]], dtype=np.float32)
    kernels = patterns.reshape(4, 4) * .5
    np.testing.assert_array_equal(kernels @ kernels.T, np.eye(4))
    tensors = torch.from_numpy(patterns[:, None])
    bands = haar.HaarDWT2D()(tensors)
    coefficients = np.column_stack([b.numpy().ravel() for b in bands])
    np.testing.assert_array_equal(coefficients, 2 * np.eye(4))
    torch.testing.assert_close(haar.HaarIDWT2D()(*bands), tensors, rtol=0, atol=0)
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 8,
                         'pdf.fonttype': 42, 'svg.fonttype': 'none'})
    fig = plt.figure(figsize=(width_mm / 25.4, width_mm / 180 * 108 / 25.4))
    gs = fig.add_gridspec(3, 4, left=.065, right=.965, bottom=.10, top=.88,
                          height_ratios=[1.12, 1.4, .54], wspace=.40, hspace=.65)
    names = ['Constant', 'Horizontal change', 'Vertical change', 'Joint change']
    labels = ['LL', 'LH', 'HL', 'HH']
    formulas = [r'$LL=\frac{a+b+c+d}{2}$', r'$LH=\frac{a-b+c-d}{2}$',
                r'$HL=\frac{a+b-c-d}{2}$', r'$HH=\frac{a-b-c+d}{2}$']
    for i, pattern in enumerate(patterns):
        ax = fig.add_subplot(gs[0, i])
        ax.imshow(pattern, cmap='RdBu_r', vmin=-1, vmax=1, interpolation='nearest')
        for row in range(2):
            for col in range(2):
                ax.text(col, row, f'{pattern[row,col]:+.0f}', ha='center', va='center', color='white', fontsize=10)
        ax.set_xticks([]); ax.set_yticks([])
        ax.set_title(f'({chr(97+i)}) {names[i]}', fontsize=8, pad=7)
        for v in [.5]:
            ax.axvline(v,color='white',lw=1);ax.axhline(v,color='white',lw=1)
    ax = fig.add_subplot(gs[1, :])
    ax.imshow(coefficients, cmap='Blues', vmin=0, vmax=2, aspect='auto', interpolation='nearest')
    for row in range(4):
        for col in range(4):
            ax.text(col, row, f'{coefficients[row,col]:.0f}', ha='center',va='center',
                    color='white' if row==col else '#26333D',fontsize=10)
    ax.set_xticks(range(4));ax.set_xticklabels(labels)
    ax.set_yticks(range(4));ax.set_yticklabels(['(a)', '(b)', '(c)', '(d)'])
    ax.set_xticks(np.arange(-.5,4,1),minor=True);ax.set_yticks(np.arange(-.5,4,1),minor=True)
    ax.grid(which='minor',color='white',linewidth=1);ax.tick_params(which='both',length=0)
    ax.set_title('Orthonormal Haar coefficients for the four local patterns',fontsize=8.5,pad=8)
    for i, formula in enumerate(formulas):
        ax=fig.add_subplot(gs[2,i]);ax.axis('off');ax.text(.5,.5,formula,ha='center',va='center',fontsize=9)
    fig.text(.5,.965,'Local 2 × 2 patterns and directional Haar responses',ha='center',va='top',fontsize=10)
    fig.text(.5,.037,'Block layout: [[a, b], [c, d]]   |   Each kernel uses ±1/2   |   Exact inverse reconstruction',ha='center',fontsize=8)
    output_dir.mkdir(parents=True,exist_ok=True)
    paths=[]
    for extension in ['png','pdf','svg']:
        p=output_dir/f'figure3_C_local.{extension}';fig.savefig(p,dpi=dpi,facecolor='white');paths.append(p)
    plt.close(fig)
    caption=('Figure 3. Directional selectivity of the orthonormal two-dimensional Haar transform. '
             'Illustrative local patterns (a–d) contain constant, left–right, top–bottom and joint '
             'variation, respectively. Annotated cells give the exact input values; red denotes +1 '
             'and blue denotes −1. The coefficient matrix lists LL, LH, HL and HH for each pattern '
             '(light: 0; dark blue: 2). The formulas apply to a block [[a,b],[c,d]] and use a '
             'normalization factor of 1/2. The four unmodified subbands reconstruct each block '
             'exactly. These patterns explain the transform and are not learned model activations.\n')
    p=output_dir/'figure3_C_local_caption.md';p.write_text(caption,encoding='utf-8');paths.append(p)
    meta={'kind':'illustrative patterns, not empirical feature maps','size_mm':[width_mm,width_mm*.6],
          'size_profile':'custom','min_font_pt':8,
          'dpi':dpi,'patterns':patterns.tolist(),'coefficients':coefficients.tolist(),
          'kernel_gram_matrix':(kernels @ kernels.T).tolist(),
          'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
          'operator_sha256':hashlib.sha256((ROOT/'rvwnet/models/backbones/haar_wavelet.py').read_bytes()).hexdigest(),
          'actual_model_operator_verified':True,'exact_reconstruction_verified':True,
          'outputs':[{'path':p.name,'sha256':hashlib.sha256(p.read_bytes()).hexdigest()} for p in paths]}
    (output_dir/'figure3_C_local_build.json').write_text(json.dumps(meta,indent=2)+'\n')
    return paths


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output-dir',type=Path,default=ROOT/'visualizations/figure3_comparison')
    p.add_argument('--width-mm',type=float,default=180)
    p.add_argument('--dpi',type=int,default=600)
    a=p.parse_args()
    if not np.isfinite(a.width_mm) or a.width_mm<=0 or a.dpi<=0:p.error('Width and DPI must be positive')
    for path in create_local(a.output_dir,a.width_mm,a.dpi):print(path)


if __name__=='__main__':main()
