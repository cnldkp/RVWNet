# Datasets

Download SemanticKITTI or nuScenes from their official providers and follow their dataset terms. No dataset or pretrained checkpoint is distributed in this repository.

## SemanticKITTI

```text
data/semantickitti/
├── sequences/
│   ├── 00/velodyne/*.bin
│   ├── 00/labels/*.label
│   ├── ...
│   └── 21/velodyne/*.bin
├── semantickitti_infos_train.pkl
├── semantickitti_infos_val.pkl
├── semantickitti_infos_trainval.pkl
└── semantickitti_infos_test.pkl
```

After creating the dataset directory, run:

```bash
python tools/create_semantickitti.py --out-dir data/semantickitti
```

The original split is preserved: train sequences 00–07, 09, 10; validation sequence 08; test sequences 11–21. The generator uses the standard complete sequence lengths. Incomplete datasets require corresponding metadata rather than the full-dataset generated lists.

## nuScenes

```text
data/nuscenes/
├── samples/LIDAR_TOP/
├── lidarseg/v1.0-trainval/
├── v1.0-trainval/
├── v1.0-test/
├── nuscenes_infos_train.pkl
├── nuscenes_infos_val.pkl
└── nuscenes_infos_test.pkl
```

Provide the point clouds, nuScenes metadata and lidarseg annotations, then run:

```bash
python tools/create_nuscenes.py --root-path data/nuscenes --version v1.0
```

That command processes both trainval and test metadata. `--version v1.0-mini` processes the mini release instead. Mini metadata needs matching `ann_file` overrides when using the default full-dataset configs.

## Custom paths

Default dataset roots are relative to the repository root. To use data elsewhere, edit `data_root` in the relevant `configs/_base_/datasets/*_seg.py` file, or override all dataloader roots:

```bash
python train.py configs/rvwnet/rvwnet-semantickitti-wavelet_seg.py \
  --cfg-options \
  train_dataloader.dataset.data_root=/mnt/datasets/semantickitti \
  val_dataloader.dataset.data_root=/mnt/datasets/semantickitti \
  test_dataloader.dataset.data_root=/mnt/datasets/semantickitti
```

Changing only the top-level `data_root` with `--cfg-options` does not automatically rewrite values already copied into nested dataloader dictionaries.
