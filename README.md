# RVWNet

RVWNet is a semantic segmentation framework for range images. It combines range
and 3D geometry observations with azimuth-circular convolutions, so features at
the left and right image boundaries are treated as spatial neighbors.

## Install

```bash
python -m pip install .
```

PyTorch 2.10 or later is required.

## Quick start

```python
import torch
from rvwnet import RVWNet, build_range_features, masked_cross_entropy

# Each observation has shape [batch, channels, height, width].
range_image = torch.rand(2, 1, 64, 1024)
xyz = torch.rand(2, 3, 64, 1024)
intensity = torch.rand(2, 1, 64, 1024)
features = build_range_features(range_image, xyz, intensity)

model = RVWNet(in_channels=6, num_classes=20)
logits = model(features)  # [batch, classes, height, width]
labels = torch.zeros(2, 64, 1024, dtype=torch.long)
loss = masked_cross_entropy(logits, labels)
```

`build_range_features` concatenates range, XYZ, optional intensity, and a
validity channel; invalid range/geometry observations are zero-filled.
`masked_cross_entropy` accepts an optional boolean pixel mask and safely returns
a differentiable zero when no pixels are valid.

Run the focused checks with `python -m unittest discover -s tests`.
