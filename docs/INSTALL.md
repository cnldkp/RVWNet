# Installation

Run commands from the RVWNet repository root. Linux with a compatible NVIDIA driver is required for the original CUDA training pipeline. The core package supports Python 3.8+; the vendored optional Mamba3 requires Python 3.10+.

## Core environment

An existing local core environment was inspected with these versions:

| Component | Version |
|---|---|
| Python | 3.8.20 |
| PyTorch | 2.4.1+cu121 |
| MMCV | 2.1.0 |
| MMDetection | 3.3.0 |
| MMDetection3D | 1.4.0 |
| MMEngine | 0.11.0rc0 |
| torch-scatter | 2.1.2+pt24cu121 |
| NumPy | 1.23.5 |
| timm | 0.6.13 |

These are observed installed versions, not a clean-environment lockfile. Consult `VALIDATION.md` for actual checks. A Python 3.10 environment is a reasonable starting point for new installations, especially when enabling Mamba; a fresh install was not validated here.

1. Create and activate a dedicated environment. Install PyTorch first, choosing the CUDA build compatible with the driver. For the observed Torch version:

   ```bash
   python -m pip install torch==2.4.1 --index-url https://download.pytorch.org/whl/cu121
   ```

2. Install compiled operators matching that Torch/CUDA combination:

   ```bash
   python -m pip install torch-scatter -f https://data.pyg.org/whl/torch-2.4.0+cu121.html
   python -m pip install openmim
   mim install "mmcv==2.1.0"
   ```

   An MMCV wheel may not exist for every Python/Torch/CUDA combination. In that case MMCV needs a source build with the matching CUDA toolkit and compiler; `mmcv-lite` does not include the required operators. See the upstream [MMCV installation documentation](https://mmcv.readthedocs.io/en/latest/get_started/installation.html).

3. Install the remaining dependencies and this package:

   ```bash
   python -m pip install -r requirements.txt
   python -m pip install -e . --no-deps
   python -m pip install pytest
   python -c "import rvwnet.models, rvwnet.datasets; print('RVWNet imports OK')"
   python -m pytest tests -q
   ```

The version ranges describe the core code requirements; they do not guarantee every combination in those ranges works together.

## Optional Mamba3

The supplied wavelet configurations disable all Mamba branches. To enable a Mamba branch, use a separate compatible environment and the bundled source in `third_party/mamba`. Do not substitute an older pip Mamba package that lacks `Mamba3`.

Read `third_party/mamba/README.md`, `pyproject.toml` and `setup.py` before building. The bundled metadata requires Python >=3.10 and a separate CUDA/kernel stack including TileLang 0.1.8, Triton >=3.5, TVM FFI and quack-kernels. The local core environment above does not meet those requirements. A typical source installation, after satisfying its dependencies and installing CUDA-enabled PyTorch, is:

```bash
python -m pip install ./third_party/mamba --no-build-isolation
```

Mamba execution and a fresh dependency resolution are not certified by the core test run. Mamba-specific tests skip when the required runtime is unavailable. Original third-party names and licensing are preserved.
