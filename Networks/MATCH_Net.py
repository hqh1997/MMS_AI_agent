from typing import Dict, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from .blocks import AttentionNetGated, CrossModalCoAttention
    from .fusion import ConcatFusion, GatedConcatFusion
except ImportError:
    from blocks import AttentionNetGated, CrossModalCoAttention
    from fusion import ConcatFusion, GatedConcatFusion

__all__ = ["MATCH_Net"]


class MATCH_Net(nn.Module):
    """Multimodal attention-based fusion network for survival risk prediction."""

    SIZE_MAP = {"small": 128, "medium": 256, "big": 512}

    def __init__(
        self,
        mic_sizes: Sequence[int],
        wsi_dim: int = 1024,
        model_size: str = "medium",
        n_classes: int = 4,
        dropout: float = 0.25,
        fusion: str = "concat",
    ) -> None:
        super().__init__()
        if len(mic_sizes) != 3 or any(s <= 0 for s in mic_sizes):
            raise ValueError(
                f"mic_sizes must contain 3 positive integers [macro, radio, text], got {mic_sizes}"
            )
        if wsi_dim <= 0:
            raise ValueError(f"wsi_dim must be positive, got {wsi_dim}")
        if model_size not in self.SIZE_MAP:
            raise ValueError(
                f"Unsupported model_size '{model_size}'. Choose from {list(self.SIZE_MAP.keys())}."
            )
        if n_classes <= 0:
            raise ValueError(f"n_classes must be positive, got {n_classes}")

        embed_dim = self.SIZE_MAP[model_size]
        self.embed_dim = embed_dim
        self.n_classes = n_classes
        self.fusion = fusion

        self.wsi_encoder = nn.Sequential(
            nn.Linear(wsi_dim, embed_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
        )

        self.modality_encoders = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Linear(in_dim, embed_dim),
                    nn.ELU(),
                    nn.Dropout(dropout),
                    nn.Linear(embed_dim, embed_dim),
                    nn.ELU(),
                    nn.Dropout(dropout),
                )
                for in_dim in mic_sizes
            ]
        )

        self.co_attention_M = CrossModalCoAttention(embed_dim=embed_dim, num_heads=4, dropout=dropout)
        self.co_attention_R = CrossModalCoAttention(embed_dim=embed_dim, num_heads=4, dropout=dropout)
        self.co_attention_T = CrossModalCoAttention(embed_dim=embed_dim, num_heads=4, dropout=dropout)

        self.path_transformer_M = self._build_transformer(embed_dim, dropout)
        self.path_transformer_R = self._build_transformer(embed_dim, dropout)
        self.path_transformer_T = self._build_transformer(embed_dim, dropout)

        self.macro_transformer = self._build_transformer(embed_dim, dropout)
        self.radio_transformer = self._build_transformer(embed_dim, dropout)
        self.text_transformer = self._build_transformer(embed_dim, dropout)

        self.path_attention_head_M = AttentionNetGated(embed_dim, embed_dim, dropout=dropout, n_classes=1)
        self.path_rho_M = self._build_rho(embed_dim, dropout)

        self.path_attention_head_R = AttentionNetGated(embed_dim, embed_dim, dropout=dropout, n_classes=1)
        self.path_rho_R = self._build_rho(embed_dim, dropout)

        self.path_attention_head_T = AttentionNetGated(embed_dim, embed_dim, dropout=dropout, n_classes=1)
        self.path_rho_T = self._build_rho(embed_dim, dropout)

        self.macro_attention_head = AttentionNetGated(embed_dim, embed_dim, dropout=dropout, n_classes=1)
        self.macro_rho = self._build_rho(embed_dim, dropout)

        self.radio_attention_head = AttentionNetGated(embed_dim, embed_dim, dropout=dropout, n_classes=1)
        self.radio_rho = self._build_rho(embed_dim, dropout)

        self.text_attention_head = AttentionNetGated(embed_dim, embed_dim, dropout=dropout, n_classes=1)
        self.text_rho = self._build_rho(embed_dim, dropout)

        fusion_dims = [embed_dim] * 6
        if fusion == "concat":
            self.fusion_layer: nn.Module = ConcatFusion(
                dims=fusion_dims,
                hidden_size=embed_dim,
                output_size=embed_dim,
            )
        elif fusion == "gated_concat":
            self.fusion_layer = GatedConcatFusion(
                dims=fusion_dims,
                hidden_size=embed_dim,
                output_size=embed_dim,
            )
        else:
            raise ValueError(f"Unsupported fusion mechanism '{fusion}'. Choose 'concat' or 'gated_concat'.")

        self.classifier = nn.Linear(embed_dim, n_classes)

    @staticmethod
    def _build_transformer(embed_dim: int, dropout: float) -> nn.TransformerEncoder:
        layer = nn.TransformerEncoderLayer(
            d_model=embed_dim,
            nhead=8,
            dim_feedforward=512,
            dropout=dropout,
            activation="relu",
            batch_first=True,
        )
        return nn.TransformerEncoder(layer, num_layers=2)

    @staticmethod
    def _build_rho(embed_dim: int, dropout: float) -> nn.Sequential:
        return nn.Sequential(
            nn.Linear(embed_dim, embed_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
        )

    @staticmethod
    def _normalize_modality(x: torch.Tensor, batch_size: int, name: str) -> torch.Tensor:
        if x.ndim == 1:
            if batch_size != 1:
                raise ValueError(f"1D tensor for '{name}' is only valid when batch_size == 1.")
            return x.unsqueeze(0).unsqueeze(0)
        if x.ndim == 2:
            if x.shape[0] == batch_size:
                return x.unsqueeze(1)
            if batch_size == 1:
                return x.unsqueeze(0)
            raise ValueError(f"Batch size mismatch for '{name}': expected {batch_size}, got {x.shape[0]}.")
        if x.ndim == 3:
            if x.shape[0] != batch_size:
                raise ValueError(f"Batch size mismatch for '{name}': expected {batch_size}, got {x.shape[0]}.")
            return x
        raise ValueError(f"Expected 1D, 2D, or 3D tensor for '{name}', got shape {tuple(x.shape)}.")

    @staticmethod
    def _pool(
        tokens: torch.Tensor,
        attn_head: AttentionNetGated,
        rho: nn.Module,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        attn_scores, feats = attn_head(tokens)
        attn_weights = F.softmax(attn_scores.transpose(1, 2), dim=-1)
        pooled = torch.bmm(attn_weights, feats).squeeze(1)
        return rho(pooled), attn_weights.squeeze(1)

    def forward(
        self,
        wsi: torch.Tensor,
        macros: torch.Tensor,
        radios: torch.Tensor,
        texts: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Dict[str, torch.Tensor]]:
        if wsi.ndim == 2:
            wsi = wsi.unsqueeze(0)
        elif wsi.ndim != 3:
            raise ValueError(f"Expected 2D or 3D tensor for 'wsi', got shape {tuple(wsi.shape)}.")

        batch_size = wsi.shape[0]
        macros = self._normalize_modality(macros, batch_size, "macros")
        radios = self._normalize_modality(radios, batch_size, "radios")
        texts = self._normalize_modality(texts, batch_size, "texts")

        h_bag = self.wsi_encoder(wsi.float())
        m_bag = self.modality_encoders[0](macros.float())
        r_bag = self.modality_encoders[1](radios.float())
        t_bag = self.modality_encoders[2](texts.float())

        h_coattn_m, m_coattn = self.co_attention_M(h_bag, m_bag)
        path_trans_m = self.path_transformer_M(h_coattn_m)
        macro_trans = self.macro_transformer(m_bag)
        h_path_m, a_path_m = self._pool(path_trans_m, self.path_attention_head_M, self.path_rho_M)
        h_macro, a_macro = self._pool(macro_trans, self.macro_attention_head, self.macro_rho)

        h_coattn_r, r_coattn = self.co_attention_R(h_bag, r_bag)
        path_trans_r = self.path_transformer_R(h_coattn_r)
        radio_trans = self.radio_transformer(r_bag)
        h_path_r, a_path_r = self._pool(path_trans_r, self.path_attention_head_R, self.path_rho_R)
        h_radio, a_radio = self._pool(radio_trans, self.radio_attention_head, self.radio_rho)

        h_coattn_t, t_coattn = self.co_attention_T(h_bag, t_bag)
        path_trans_t = self.path_transformer_T(h_coattn_t)
        text_trans = self.text_transformer(t_bag)
        h_path_t, a_path_t = self._pool(path_trans_t, self.path_attention_head_T, self.path_rho_T)
        h_text, a_text = self._pool(text_trans, self.text_attention_head, self.text_rho)

        fused = self.fusion_layer(h_path_m, h_macro, h_path_r, h_radio, h_path_t, h_text)
        logits = self.classifier(fused)
        hazards = torch.sigmoid(logits)
        survs = torch.cumprod(1.0 - hazards, dim=1)
        probs = F.softmax(logits, dim=1)

        attention_scores = {
            "M_coattn": m_coattn,
            "R_coattn": r_coattn,
            "T_coattn": t_coattn,
            "macro": a_macro,
            "radio": a_radio,
            "text": a_text,
            "A_path_M": a_path_m,
            "A_path_R": a_path_r,
            "A_path_T": a_path_t,
        }
        return hazards, survs, probs, attention_scores

    def get_trainable_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
