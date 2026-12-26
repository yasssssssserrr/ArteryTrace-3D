"""Turn the logits of several models into one label map without holding full-size probabilities."""

import numpy as np
import torch
import torch.nn.functional as F

SLAB_BYTES = 256 * 1024**2


def resample_slab(logits, start, stop, shape):
    """Slices start:stop of a trilinear resize to `shape`, adapted from UZH's inference code."""
    classes, depth, height, width = logits.shape
    # Same voxel-centre mapping as F.interpolate(align_corners=False).
    position = (torch.arange(start, stop, dtype=torch.float64) + 0.5) * (depth / shape[0]) - 0.5
    lower = torch.floor(position)
    weight = (position - lower).float().view(1, -1, 1, 1).to(logits.device)
    first = lower.long().clamp(0, depth - 1).to(logits.device)
    second = (lower.long() + 1).clamp(0, depth - 1).to(logits.device)
    slab = logits[:, first].float() * (1 - weight) + logits[:, second].float() * weight
    if (height, width) == tuple(shape[1:]):
        return slab
    flat = slab.reshape(1, -1, height, width)
    resized = F.interpolate(flat, size=tuple(shape[1:]), mode="bilinear")
    return resized.reshape(classes, stop - start, *shape[1:])


def resampled_slabs(logits, shape, absent, device):
    step = max(1, SLAB_BYTES // (4 * len(logits) * shape[1] * shape[2]))
    for start in range(0, shape[0], step):
        stop = min(start + step, shape[0])
        slab = resample_slab(logits, start, stop, shape).to(device)
        slab[list(absent)] = -torch.inf
        yield start, stop, slab


def fuse(sources, shape, device="cpu"):
    """Average the softmax of every source at `shape` and return the most likely label."""
    shape = tuple(int(size) for size in shape)
    total = None
    for logits in sources:
        if total is None:
            total = torch.zeros((len(logits), *shape), dtype=torch.float16)
        for start, stop, slab in resampled_slabs(logits, shape, (), device):
            total[:, start:stop] += slab.softmax(0).to("cpu", total.dtype)
        del logits
    labels = np.empty(shape, dtype=np.uint8)
    for start in range(shape[0]):
        labels[start] = total[:, start].float().argmax(0).numpy()
    return labels


def most_likely(logits, shape, absent=(), device="cpu"):
    """Label one model's logits at `shape`, without storing full-size probabilities."""
    shape = tuple(int(size) for size in shape)
    labels = np.empty(shape, dtype=np.uint8)
    for start, stop, slab in resampled_slabs(logits, shape, absent, device):
        labels[start:stop] = slab.argmax(0).cpu().numpy()
    return labels


def merge(arteries, extended, first_new_label=37):
    """Keep the artery model's vessels and add only the new classes around them."""
    return np.where(arteries > 0, arteries, np.where(extended >= first_new_label, extended, 0)).astype(np.uint8)
