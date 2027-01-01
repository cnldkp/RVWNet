# Source attribution and licensing

## Existing project implementation

RVWNet was organized from the current working tree supplied by the author. Its original local package was named FRNet. Project identifiers were renamed to RVWNet; this rename does not imply that inherited model components or generic algorithms were newly authored.

The inherited baseline comes from [FRNet: Frustum-Range Networks for Scalable LiDAR Segmentation](https://github.com/Xiangxu-0103/FRNet). The upstream repository identifies its license as Apache-2.0. A byte-identical copy of its license, including the original Open-MMLab copyright notice, is retained in [third_party/licenses/FRNet-LICENSE](third_party/licenses/FRNet-LICENSE). The license was retrieved from the upstream GitHub license endpoint when preparing the public README; this does not establish the exact upstream commit from which the supplied workspace was originally derived.

The supplied research workspace contains wavelet/context extensions, their configurations, and training/evaluation utilities. Release preparation changed project identifiers and filenames, made paths portable, and applied the corrections documented in [docs/VALIDATION.md](docs/VALIDATION.md). Inherited components remain attributed to their original authors; this description does not claim new authorship of those components.

The supplied workspace had no project-level LICENSE. No repository-wide license has been assigned here to RVWNet-specific additions, and no copyright ownership has been inferred. Consult the maintainer about reuse terms for those additions before treating the entire repository as generally reusable open-source software.

## Mamba

`third_party/mamba/` is copied from the supplied `mamba/` directory. Its implementation, README, AUTHORS and Apache License 2.0 are retained unchanged. Upstream: https://github.com/state-spaces/mamba . The version declared in the supplied source is `2.3.2.post1`; no upstream commit identity is inferred from that version string.

Only generated caches, compiled artifacts and upstream GitHub automation were omitted. The source is included for the optional Mamba3 branches; those branches are disabled in the supplied default experiment configs.

## Other dependencies and inherited components

The implementation uses PyTorch, OpenMMLab/MMEngine/MMCV/MMDetection/MMDetection3D, torch-scatter, timm, nuScenes devkit and other dependencies declared in `requirements/runtime.txt`. Each retains its own terms. The frequency fusion component remains named `FreqFusion`, and generic wavelet/projection/Mamba identifiers are retained. Original in-file attribution comments remain in place.

The unused `VMamba/` project nested inside the original backbone directory is not required by the project imports and is omitted from this distribution. It remains in the original workspace.
