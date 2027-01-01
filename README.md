# RVWNet

**LiDAR semantic segmentation with range-view wavelet refinement.**

[Installation](#installation) · [Data Preparation](#data-preparation) · [Getting Started](#getting-started) · [Main Results](#main-results) · [License](#license) · [Acknowledgements](#acknowledgements)

## About

RVWNet is a LiDAR semantic segmentation framework that combines range-view features with mask-aware wavelet refinement and anisotropic wavelet context. This repository provides PyTorch implementations, training configurations, and evaluation tools for SemanticKITTI and nuScenes, built on [FRNet](https://github.com/Xiangxu-0103/FRNet) and [MMDetection3D](https://github.com/open-mmlab/mmdetection3d).

The codebase includes:

- Point/frustum and range-view feature processing inherited from the FRNet baseline.
- Mask-aware Haar wavelet refinement and multi-stage anisotropic wavelet context.
- Baseline, wavelet, and all-one occupancy-mask ablation configurations for both datasets.
- Data conversion, distributed training, evaluation, profiling, and visualization tools.

Optional Mamba3 components are included in `third_party/mamba/`. **Mamba branches are disabled in the supplied configurations** and require a separate compatible runtime when enabled.

## Installation

The training pipeline requires Linux, an NVIDIA GPU, and compatible PyTorch, CUDA, MMCV, and torch-scatter builds. The inspected core environment uses:

| Component | Version |
| --- | --- |
| Python | 3.8.20 |
| PyTorch | 2.4.1+cu121 |
| MMCV | 2.1.0 |
| MMDetection | 3.3.0 |
| MMDetection3D | 1.4.0 |
| torch-scatter | 2.1.2+pt24cu121 |

See [INSTALL.md](docs/INSTALL.md) for installation steps, compiled-operator compatibility, and optional Mamba3 requirements. These are observed environment versions, not a validated fresh-install lockfile. Optional Mamba3 requires Python 3.10 or newer.

```bash
git clone https://github.com/cnldkp/RVWNet.git
cd RVWNet

# Install compatible PyTorch, CUDA-enabled MMCV, and torch-scatter first.
# Follow docs/INSTALL.md, then install the remaining requirements:
python -m pip install -r requirements.txt
python -m pip install -e . --no-deps
```

`mmcv-lite` does not provide the compiled operators required by this project.

## Data Preparation

Download the datasets from their official providers and follow their respective access and usage terms:

- [SemanticKITTI](https://www.semantic-kitti.org/dataset.html): LiDAR scans and semantic labels; see also the [official dataset API](https://github.com/PRBonn/semantic-kitti-api).
- [nuScenes](https://www.nuscenes.org/nuscenes): LiDAR samples, metadata, and lidarseg annotations.

Place the data under `data/semantickitti/` and `data/nuscenes/`, or configure your own dataset roots. See [DATASETS.md](docs/DATASETS.md) for complete directory layouts, splits, and path overrides.

After preparing the data, generate the metadata from the repository root:

```bash
# SemanticKITTI: generate train/val/trainval/test metadata.
python tools/create_semantickitti.py --out-dir data/semantickitti

# nuScenes: requires both trainval and test metadata/data.
python tools/create_nuscenes.py --root-path data/nuscenes --version v1.0
```

Datasets, generated metadata, model weights, and prediction files are not distributed with this repository.

## Getting Started

Run the following commands from the repository root after installing dependencies and preparing the datasets.

### Available Configurations

| Dataset | Baseline | Wavelet | All-one Mask Ablation |
| --- | --- | --- | --- |
| SemanticKITTI | [Config](configs/rvwnet/rvwnet-semantickitti_seg.py) | [Config](configs/rvwnet/rvwnet-semantickitti-wavelet_seg.py) | [Config](configs/rvwnet/rvwnet-semantickitti-wavelet-allone_seg.py) |
| nuScenes | [Config](configs/rvwnet/rvwnet-nuscenes_seg.py) | [Config](configs/rvwnet/rvwnet-nuscenes-wavelet_seg.py) | [Config](configs/rvwnet/rvwnet-nuscenes-wavelet-allone_seg.py) |

The wavelet configurations enable mask-aware refinement and anisotropic wavelet context. The all-one variants retain the wavelet architecture while replacing the occupancy mask with ones. These configuration variants are provided for training and ablation; their correspondence to the reported results below has not been established in this release.

### Training

Single GPU:

```bash
# SemanticKITTI
python train.py configs/rvwnet/rvwnet-semantickitti-wavelet_seg.py \
  --work-dir work_dirs/rvwnet-semantickitti

# nuScenes
python train.py configs/rvwnet/rvwnet-nuscenes-wavelet_seg.py \
  --work-dir work_dirs/rvwnet-nuscenes
```

Multiple GPUs; the example uses two GPUs:

```bash
bash dist_train.sh configs/rvwnet/rvwnet-semantickitti-wavelet_seg.py 2 \
  --work-dir work_dirs/rvwnet-semantickitti
```

Training starts from scratch by default. Add `--resume` with the same work directory to resume from its latest checkpoint. Training logs and checkpoints are written under the selected work directory.

### Evaluation

Use a checkpoint trained with the matching model configuration. The paths below are examples; supply your own checkpoint files.

```bash
# SemanticKITTI validation
python test.py configs/rvwnet/rvwnet-semantickitti-wavelet_seg.py \
  checkpoints/rvwnet-semantickitti.pth

# nuScenes validation
python test.py configs/rvwnet/rvwnet-nuscenes-wavelet_seg.py \
  checkpoints/rvwnet-nuscenes.pth

# Distributed SemanticKITTI validation on two GPUs
bash dist_test.sh configs/rvwnet/rvwnet-semantickitti-wavelet_seg.py \
  checkpoints/rvwnet-semantickitti.pth 2
```

The supplied configurations use the validation dataloader for evaluation. These commands do not submit results to dataset test servers.

### Tools and Checks

```bash
python tools/profile_model.py --help
python tools/visualize_semantickitti_frame.py --help
python tools/evaluate_semantickitti_distance.py --help

python -m pip install -r requirements/dev.txt
python -m pytest tests -q
```

Distance-based evaluation operates on existing exported predictions; check the tool arguments and provide the corresponding paths before running it. GitHub Actions checks syntax and selected evaluation utilities; complete model tests require the core dependencies.

## Main Results

The project reports the following validation results:

| Dataset | Split | mIoU (%) | Pretrained Checkpoint |
| --- | --- | ---: | --- |
| SemanticKITTI | Validation | 70.4 | Not released |
| nuScenes | Validation | 78.3 | Not released |

These values are author-reported in the original RVWNet project description. This code release has not independently reproduced them, and does not yet include trained weights or an exact result-to-configuration mapping. Full dataset training, inference, and optional Mamba3 execution are outside the completed checks. See [VALIDATION.md](docs/VALIDATION.md) for the recorded checks and their limits.

## Project Structure

```text
RVWNet/
├── configs/             # Dataset, model, schedule, and experiment configurations
├── rvwnet/              # Models, datasets, and data transforms
├── tools/               # Data conversion, evaluation, profiling, and visualization
├── tests/               # Module and utility tests
├── third_party/         # Optional Mamba source and third-party license copies
├── requirements/        # Runtime and development dependencies
├── docs/                # Installation, data preparation, and validation details
├── train.py             # Training entry point
├── test.py              # Evaluation entry point
├── dist_train.sh        # Distributed training launcher
└── dist_test.sh         # Distributed evaluation launcher
```

## Citation

RVWNet paper metadata and a BibTeX entry are not included in this release. For now, refer to this repository at https://github.com/cnldkp/RVWNet. For the inherited baseline, refer to the [FRNet paper and citation](https://github.com/Xiangxu-0103/FRNet#citation).

## Acknowledgements

This implementation builds on [FRNet: Frustum-Range Networks for Scalable LiDAR Segmentation](https://github.com/Xiangxu-0103/FRNet) and the [MMDetection3D](https://github.com/open-mmlab/mmdetection3d), [MMCV](https://github.com/open-mmlab/mmcv), and [MMEngine](https://github.com/open-mmlab/mmengine) toolkits. We thank their authors and maintainers.

We also acknowledge [Mamba](https://github.com/state-spaces/mamba), [SemanticKITTI](https://www.semantic-kitti.org/dataset.html), and [nuScenes](https://www.nuscenes.org/nuscenes). Third-party code and dependencies retain their respective notices and terms; details are listed in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

## License

The FRNet baseline is provided upstream under the Apache License 2.0; a copy is retained in [FRNet-LICENSE](third_party/licenses/FRNet-LICENSE). Bundled Mamba code retains its [Apache-2.0 license](third_party/mamba/LICENSE).

A repository-wide license for RVWNet-specific additions has not yet been specified. Public availability alone does not grant a general reuse license for those additions; contact the maintainer to clarify reuse terms. Dataset licenses and access restrictions apply separately.

## Questions

For installation questions or bug reports, please [open an issue](https://github.com/cnldkp/RVWNet/issues) with your environment, configuration, command, and error log. Do not include private data or credentials.
