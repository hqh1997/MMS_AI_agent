from typing import Tuple

import torch
import torch.nn as nn

__all__ = ["AttentionNetGated", "CrossModalCoAttention"]


class AttentionNetGated(nn.Module):
    """Gated attention pooling network for scoring instance embeddings."""

    def __init__(
        self,
        input_dim: int = 256,
        hidden_dim: int = 256,
        dropout: float = 0.25,
        n_classes: int = 1,
    ) -> None:
        super().__init__()
        attn_a = [nn.Linear(input_dim, hidden_dim), nn.Tanh()]
        attn_b = [nn.Linear(input_dim, hidden_dim), nn.Sigmoid()]
        if dropout > 0:
            attn_a.append(nn.Dropout(dropout))
            attn_b.append(nn.Dropout(dropout))

        self.attention_a = nn.Sequential(*attn_a)
        self.attention_b = nn.Sequential(*attn_b)
        self.attention_c = nn.Linear(hidden_dim, n_classes)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        a = self.attention_a(x)
        b = self.attention_b(x)
        scores = self.attention_c(a * b)
        return scores, x


class CrossModalCoAttention(nn.Module):
    """Cross-modal multi-head co-attention with residual layer normalization."""

    def __init__(
        self,
        embed_dim: int = 256,
        num_heads: int = 4,
        dropout: float = 0.25,
    ) -> None:
        super().__init__()
        if embed_dim % num_heads != 0:
            raise ValueError(
                f"embed_dim ({embed_dim}) must be divisible by num_heads ({num_heads})"
            )
        self.attn = nn.MultiheadAttention(
            embed_dim=embed_dim,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.norm = nn.LayerNorm(embed_dim)

    def forward(
        self,
        key_value: torch.Tensor,
        query: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        attn_out, attn_weights = self.attn(
            query=query,
            key=key_value,
            value=key_value,
            need_weights=True,
        )
        out = self.norm(query + attn_out)
        return out, attn_weights
