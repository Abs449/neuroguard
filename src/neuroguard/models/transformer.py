"""Small patch Transformer: 0.25 s patches across all channels, a [CLS] token, 2 encoder layers."""

from __future__ import annotations

import torch
from torch import nn


class EEGTransformer(nn.Module):
    def __init__(self, n_channels: int = 18, n_samples: int = 512, fs: int = 128, d_model: int = 64,
                 heads: int = 4, layers: int = 2, dropout: float = 0.1):
        super().__init__()
        patch = fs // 4
        self.n_tokens = n_samples // patch
        self.embed = nn.Conv1d(n_channels, d_model, patch, stride=patch)
        self.cls = nn.Parameter(torch.zeros(1, 1, d_model))
        self.pos = nn.Parameter(torch.randn(1, self.n_tokens + 1, d_model) * 0.02)
        layer = nn.TransformerEncoderLayer(d_model, heads, d_model * 2, dropout, batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.head = nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # x: (B, C, T)
        tokens = self.embed(x).transpose(1, 2)  # (B, N, D)
        tokens = torch.cat([self.cls.expand(x.shape[0], -1, -1), tokens], dim=1) + self.pos
        return self.head(self.encoder(tokens)[:, 0]).squeeze(-1)
