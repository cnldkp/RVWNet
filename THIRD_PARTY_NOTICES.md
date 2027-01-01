# Source attribution and licensing

## Existing project implementation

RVWNet was organized from the current working tree supplied by the author. Its original local package was named FRNet. Project identifiers were renamed to RVWNet; this rename does not imply that inherited model components or generic algorithms were newly authored.

The supplied workspace had no top-level LICENSE or authoritative license statement for its first-party/baseline code. No new license or copyright ownership has been inferred. The author should determine the applicable baseline/project license before describing the entire repository as open source.

## Mamba

`third_party/mamba/` is copied from the supplied `mamba/` directory. Its implementation, README, AUTHORS and Apache License 2.0 are retained unchanged. Upstream: https://github.com/state-spaces/mamba . The version declared in the supplied source is `2.3.2.post1`; no upstream commit identity is inferred from that version string.

Only generated caches, compiled artifacts and upstream GitHub automation were omitted. The source is included for the optional Mamba3 branches; those branches are disabled in the supplied default experiment configs.

## Other dependencies and inherited components

The implementation uses PyTorch, OpenMMLab/MMEngine/MMCV/MMDetection/MMDetection3D, torch-scatter, timm, nuScenes devkit and other dependencies declared in `requirements/runtime.txt`. Each retains its own terms. The frequency fusion component remains named `FreqFusion`, and generic wavelet/projection/Mamba identifiers are retained. Original in-file attribution comments remain in place.

The unused `VMamba/` project nested inside the original backbone directory is not required by the project imports and is omitted from this distribution. It remains in the original workspace.
