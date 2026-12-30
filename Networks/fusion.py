from typing import Sequence

import torch
import torch.nn as nn

__all__ = ["ConcatFusion", "GatedConcatFusion"]


class ConcatFusion(nn.Module):
    """Concatenate modality embeddings along the feature dimension and project."""

    def __init__(
        self,
        dims: Sequence[int],
        hidden_size: int = 256,
        output_size: int = 256,
    ) -> None:
        super().__init__()
        if not dims or any(d <= 0 for d in dims):
            raise ValueError(f"dims must be a non-empty sequence of positive integers, got {dims}")
        self.dims = list(dims)
        self.fusion_layer = nn.Sequential(
            nn.Linear(sum(self.dims), hidden_size),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_size, output_size),
            nn.ReLU(inplace=True),
        )

    def forward(self, *inputs: torch.Tensor) -> torch.Tensor:
        if len(inputs) != len(self.dims):
            raise ValueError(f"Expected {len(self.dims)} inputs, got {len(inputs)}")
        concat = torch.cat(inputs, dim=-1)
        return self.fusion_layer(concat)


class GatedConcatFusion(nn.Module):
    """Apply per-modality sigmoid gates before concatenating and projecting."""

    def __init__(
        self,
        dims: Sequence[int],
        hidden_size: int = 256,
        output_size: int = 256,
    ) -> None:
        super().__init__()
        if not dims or any(d <= 0 for d in dims):
            raise ValueError(f"dims must be a non-empty sequence of positive integers, got {dims}")
        self.dims = list(dims)
        self.gates = nn.ModuleList(
            [nn.Sequential(nn.Linear(dim, 1), nn.Sigmoid()) for dim in self.dims]
        )
        self.fusion_layer = nn.Sequential(
            nn.Linear(sum(self.dims), hidden_size),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_size, output_size),
            nn.ReLU(inplace=True),
        )

    def forward(self, *inputs: torch.Tensor) -> torch.Tensor:
        if len(inputs) != len(self.dims):
            raise ValueError(f"Expected {len(self.dims)} inputs, got {len(inputs)}")
        gated = [item * gate(item) for gate, item in zip(self.gates, inputs)]
        concat = torch.cat(gated, dim=-1)
        return self.fusion_layer(concat)
