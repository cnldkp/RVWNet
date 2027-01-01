# RVWNet naming and migration

| Original identifier/path | Current identifier/path |
|---|---|
| `frnet/` | `rvwnet/` |
| `FRNet` | `RVWNet` |
| `FRNetBackbone` | `RVWNetBackbone` |
| `FRHead` | `RVWNetHead` |
| `models/segmentors/frnet.py` | `models/segmentors/rvwnet.py` |
| `models/backbones/frnet_backbone.py` | `models/backbones/rvwnet_backbone.py` |
| `models/decode_heads/frnet_head.py` | `models/decode_heads/rvwnet_head.py` |
| `configs/frnet/frnet-*.py` | `configs/rvwnet/rvwnet-*.py` |
| `configs/_base_/models/frnet.py` | `configs/_base_/models/rvwnet.py` |
| `HoughVoting.py` | `hough_voting.py` |
| `freqFusion.py` | `frequency_fusion.py` |
| `tools/createPKL.py` | `tools/create_semantickitti_frame_info.py` |
| `mamba/` | `third_party/mamba/` |

Python imports, registry type strings, `__all__`, inheritance, config references, tools and tests were updated together. Generic algorithm names such as `HaarDWT2D`, `SpatialMamba3`, `FrustumHead` and `FreqFusion` retain their meaning. The public project names are RVWNet throughout. The original top-level `main.py` was an IDE greeting, and `tools/PointCloudSegment.py` was an IDE dummy failing test; both remain only in the original workspace.

The latest on-disk source, including uncommitted and untracked modules, was copied. Source Git history/configuration, experiment logs, model weights, predictions, data, historical planning and unused VMamba were omitted. The original workspace is retained.

The default local checkpoint was replaced with `load_from=None`, TensorBoard now uses the Runner work directory, dataset paths and figure defaults are relative, and training output defaults to `work_dirs/`. Context enable flags, label maps and optimization schedules are retained. The validation record documents a nuScenes auxiliary-head channel correction and zero initialization of the wavelet output bias; these are explicit behavior fixes beyond renaming.

For an ordinary tensor `state_dict`, renaming Python classes does not itself rename its parameter keys. This is not a checkpoint compatibility guarantee: select the matching architecture/configuration and inspect missing/unexpected keys. Full pickled model objects or external scripts referring to the old Python module paths require migration. No compatibility alias for `frnet` is shipped.

Local hash/copy/verification evidence is stored in the ignored `.migration/` directory, which is excluded from GitHub uploads.
