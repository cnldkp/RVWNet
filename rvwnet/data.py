import torch


def build_range_features(range_image, xyz, intensity=None):
    """Build model input channels from range, XYZ, optional intensity, and validity."""
    if range_image.ndim != 4 or range_image.shape[1] != 1:
        raise ValueError("range_image must have shape [batch, 1, height, width]")
    if xyz.ndim != 4 or xyz.shape[1] != 3 or xyz.shape[0] != range_image.shape[0] or xyz.shape[2:] != range_image.shape[2:]:
        raise ValueError("xyz must have shape [batch, 3, height, width] matching range_image")
    if intensity is not None and (
        intensity.ndim != 4
        or intensity.shape[1] != 1
        or intensity.shape[0] != range_image.shape[0]
        or intensity.shape[2:] != range_image.shape[2:]
    ):
        raise ValueError("intensity must have shape [batch, 1, height, width] matching range_image")

    valid = torch.isfinite(range_image) & (range_image > 0) & torch.isfinite(xyz).all(dim=1, keepdim=True)
    safe_range = torch.where(valid, range_image, 0)
    safe_xyz = torch.where(valid, xyz, 0)
    features = [safe_range, safe_xyz]
    if intensity is not None:
        safe_intensity = torch.where(valid & torch.isfinite(intensity), intensity, 0)
        features.append(safe_intensity)
    features.append(valid.to(dtype=range_image.dtype))
    return torch.cat(features, dim=1)
