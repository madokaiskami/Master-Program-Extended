"""PyTorch vector-input fusion models for EEG + prosody emotion classification."""

from __future__ import annotations

import torch
from torch import nn


class LateFusionNet(nn.Module):
    """Late fusion via averaging modality-specific logits."""

    def __init__(
        self,
        eeg_dim: int,
        prosody_dim: int,
        n_classes: int,
        hidden_dim: int = 128,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        self.eeg_mlp = nn.Sequential(
            nn.Linear(eeg_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, n_classes),
        )
        self.pro_mlp = nn.Sequential(
            nn.Linear(prosody_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, n_classes),
        )

    def forward(self, x_eeg, x_pro):
        logits_eeg = self.eeg_mlp(x_eeg)
        logits_pro = self.pro_mlp(x_pro)
        return 0.5 * (logits_eeg + logits_pro)


class GatedFusionNet(nn.Module):
    """Prosody-conditioned gating over EEG features, then MLP classification."""

    def __init__(
        self,
        eeg_dim: int,
        prosody_dim: int,
        n_classes: int,
        hidden_dim: int = 128,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        self.gate = nn.Sequential(
            nn.Linear(prosody_dim, eeg_dim),
            nn.Sigmoid(),
        )
        self.classifier = nn.Sequential(
            nn.Linear(eeg_dim + prosody_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, n_classes),
        )

    def forward(self, x_eeg, x_pro):
        gate = self.gate(x_pro)
        gated_eeg = x_eeg * gate
        fused = torch.cat([gated_eeg, x_pro], dim=1)
        return self.classifier(fused)


class CrossAttentionFusionNet(nn.Module):
    """Cross-attention where EEG tokens attend to prosody tokens."""

    def __init__(
        self,
        eeg_dim: int,
        prosody_dim: int,
        n_classes: int,
        d_model: int = 64,
        num_heads: int = 4,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        if d_model % num_heads != 0:
            raise ValueError("d_model must be divisible by num_heads")

        self.eeg_proj = nn.Linear(1, d_model)
        self.pro_proj = nn.Linear(1, d_model)
        self.cross_attn = nn.MultiheadAttention(
            embed_dim=d_model,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.norm = nn.LayerNorm(d_model)
        self.classifier = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, n_classes),
        )

    def forward(self, x_eeg, x_pro):
        eeg_tokens = self.eeg_proj(x_eeg.unsqueeze(-1))
        pro_tokens = self.pro_proj(x_pro.unsqueeze(-1))
        attended, _ = self.cross_attn(query=eeg_tokens, key=pro_tokens, value=pro_tokens)
        pooled = self.norm(attended + eeg_tokens).mean(dim=1)
        return self.classifier(pooled)


def build_fusion_model(model_name: str, eeg_dim: int, prosody_dim: int, n_classes: int) -> nn.Module:
    if model_name == "latefusion":
        return LateFusionNet(eeg_dim=eeg_dim, prosody_dim=prosody_dim, n_classes=n_classes)
    if model_name == "gating":
        return GatedFusionNet(eeg_dim=eeg_dim, prosody_dim=prosody_dim, n_classes=n_classes)
    if model_name == "crossattn":
        return CrossAttentionFusionNet(eeg_dim=eeg_dim, prosody_dim=prosody_dim, n_classes=n_classes)
    raise ValueError(f"Unknown fusion model: {model_name}")


__all__ = [
    "LateFusionNet",
    "GatedFusionNet",
    "CrossAttentionFusionNet",
    "build_fusion_model",
]
