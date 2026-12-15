import torch
import torch.nn.functional as F


def masked_cross_entropy(logits, labels, valid_mask=None, ignore_index=-100):
    """Cross entropy over valid pixels; an empty valid set returns zero loss."""
    if logits.ndim != 4:
        raise ValueError("logits must have shape [batch, classes, height, width]")
    if labels.ndim != 3 or labels.shape != (logits.shape[0], *logits.shape[2:]):
        raise ValueError("labels must have shape [batch, height, width] matching logits")
    if valid_mask is not None:
        if valid_mask.shape != labels.shape:
            raise ValueError("valid_mask must match labels")
        labels = labels.masked_fill(~valid_mask.bool(), ignore_index)
    if not torch.any(labels != ignore_index):
        return logits.sum() * 0
    return F.cross_entropy(logits, labels.long(), ignore_index=ignore_index)
