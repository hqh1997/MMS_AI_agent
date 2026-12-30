from typing import Tuple

import torch.nn as nn
from monai.networks.nets import SwinUNETR

__all__ = ["build_swinunetr"]


def build_swinunetr(
    img_size: Tuple[int, int, int] = (96, 96, 96),
    in_channels: int = 3,
    out_channels: int = 2,
    feature_size: int = 48,
) -> nn.Module:
    """Build a 3D SwinUNETR segmentation model."""
    if len(img_size) != 3 or any(s <= 0 for s in img_size):
        raise ValueError(f"img_size must be a 3-tuple of positive integers, got {img_size}")
    if in_channels <= 0:
        raise ValueError(f"in_channels must be positive, got {in_channels}")
    if out_channels <= 0:
        raise ValueError(f"out_channels must be positive, got {out_channels}")
    if feature_size <= 0:
        raise ValueError(f"feature_size must be positive, got {feature_size}")

    return SwinUNETR(
        img_size=img_size,
        in_channels=in_channels,
        out_channels=out_channels,
        feature_size=feature_size,
    )
