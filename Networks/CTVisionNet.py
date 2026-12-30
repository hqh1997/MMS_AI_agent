from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from monai.networks.nets import SEResNext50

__all__ = ["CTVisionNet", "SEResNext50FeatureExtractor"]


class CTVisionNet(nn.Module):
    """3D SE-ResNeXt-50 backbone for CT feature extraction and survival prediction."""

    def __init__(
        self,
        spatial_dims: int = 3,
        in_channels: int = 1,
        feature_dim: int = 32,
        num_classes: int = 4,
    ) -> None:
        super().__init__()
        if spatial_dims not in (2, 3):
            raise ValueError(f"spatial_dims must be 2 or 3, got {spatial_dims}")
        if in_channels <= 0:
            raise ValueError(f"in_channels must be positive, got {in_channels}")
        if feature_dim <= 0:
            raise ValueError(f"feature_dim must be positive, got {feature_dim}")
        if num_classes <= 0:
            raise ValueError(f"num_classes must be positive, got {num_classes}")

        backbone = SEResNext50(
            spatial_dims=spatial_dims,
            in_channels=in_channels,
            num_classes=1,
            pretrained=False,
        )
        in_features = backbone.last_linear.in_features
        backbone.last_linear = nn.Identity()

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


SEResNext50FeatureExtractor = CTVisionNet
