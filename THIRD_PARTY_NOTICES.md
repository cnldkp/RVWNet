# Source attribution and licensing

## Existing project implementation

At the maintainer's explicit direction, RVWNet-specific additions are released under the [Apache License 2.0](LICENSE). The repository-level license does not replace or remove third-party copyright statements, notices, or applicable terms. No new copyright ownership has been inferred.

## Mamba

`third_party/mamba/` is copied from the supplied `mamba/` directory. Its implementation, README, AUTHORS and Apache License 2.0 are retained unchanged. Upstream: https://github.com/state-spaces/mamba . The version declared in the supplied source is `2.3.2.post1`; no upstream commit identity is inferred from that version string.

Only generated caches, compiled artifacts and upstream GitHub automation were omitted. The source is included for the optional Mamba3 branches; those branches are disabled in the supplied default experiment configs.

## Other dependencies and inherited components

The implementation uses PyTorch, OpenMMLab/MMEngine/MMCV/MMDetection/MMDetection3D, torch-scatter, timm, nuScenes devkit and other dependencies declared in `requirements/runtime.txt`. Each retains its own terms. The frequency fusion component remains named `FreqFusion`, and generic wavelet/projection/Mamba identifiers are retained. Original in-file attribution comments remain in place.

The unused `VMamba/` project nested inside the original backbone directory is not required by the project imports and is omitted from this distribution. It remains in the original workspace.
