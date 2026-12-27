"""Fuse photos of any size with a trained model."""
from functools import reduce

import torch
import torch.nn.functional as F

from fusion.data import to_input


@torch.no_grad()
def fuse_pair(model, image_a, image_b, max_side=1024):
    """Fuse two uint8 RGB images of the same size. Large photos: weights are predicted small, blended at full size."""
    if image_a.shape != image_b.shape:
        raise ValueError(f"the photos must have the same size, got {image_a.shape[:2]} and {image_b.shape[:2]}")
    device = next(model.parameters()).device
    a, b = (torch.from_numpy(im).permute(2, 0, 1)[None].float().to(device) for im in (image_a, image_b))
    in_a, in_b = (to_input(im)[None].to(device) for im in (image_a, image_b))
    height, width = a.shape[2:]
    scale = max_side / max(height, width)
    if scale < 1:
        size = (max(1, round(height * scale)), max(1, round(width * scale)))
        in_a, in_b = (F.interpolate(x, size=size, mode="bilinear", antialias=True) for x in (in_a, in_b))
    weight_b = model(in_a, in_b)[1][:, 2:3]
    if scale < 1:
        weight_b = F.interpolate(weight_b, size=(height, width), mode="bilinear")
    fused = a * (1 - weight_b) + b * weight_b
    return fused[0].round().clamp(0, 255).byte().permute(1, 2, 0).cpu().numpy()


def fuse(model, images, max_side=1024):
    """Fuse two or more photos, one after the other."""
    return reduce(lambda a, b: fuse_pair(model, a, b, max_side), images)
