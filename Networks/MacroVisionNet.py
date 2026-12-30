from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models

__all__ = ["MacroVisionNet", "resnext50_32x4d"]


class MacroVisionNet(nn.Module):
    """ResNeXt-50 backbone adapted for macro-level feature extraction and survival prediction."""

    def __init__(
        self,
        in_channels: int = 16,
        feature_dim: int = 32,
        num_classes: int = 4,
    ) -> None:
        super().__init__()
        if in_channels <= 0:
            raise ValueError(f"in_channels must be positive, got {in_channels}")
        if feature_dim <= 0:
            raise ValueError(f"feature_dim must be positive, got {feature_dim}")
        if num_classes <= 0:
            raise ValueError(f"num_classes must be positive, got {num_classes}")

        backbone = models.resnext50_32x4d(weights=None)
        backbone.conv1 = nn.Conv2d(
            in_channels,
            backbone.conv1.out_channels,
            kernel_size=7,
            stride=2,
            padding=3,
            bias=False,
        )
        nn.init.kaiming_normal_(backbone.conv1.weight, mode="fan_out", nonlinearity="relu")

        in_features = backbone.fc.in_features
        backbone.fc = nn.Identity()

        self.backbone = backbone
        self.fc = nn.Linear(in_features, feature_dim)
        self.norm = nn.LayerNorm(feature_dim)
        self.act = nn.ReLU(inplace=True)
        self.classifier = nn.Linear(feature_dim, num_classes)

    def forward(
        self, x: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        features = self.backbone(x)
        embedded = self.act(self.norm(self.fc(features)))
        logits = self.classifier(embedded)
        hazards = torch.sigmoid(logits)
        survs = torch.cumprod(1.0 - hazards, dim=1)
        probs = F.softmax(logits, dim=1)
        return features, hazards, survs, probs


def resnext50_32x4d(
    in_channels: int = 16,
    feature_dim: int = 32,
    num_classes: int = 4,
) -> MacroVisionNet:
    """Build a MacroVisionNet instance backed by ResNeXt-50 (32x4d)."""
    return MacroVisionNet(
        in_channels=in_channels,
        feature_dim=feature_dim,
        num_classes=num_classes,
    )
