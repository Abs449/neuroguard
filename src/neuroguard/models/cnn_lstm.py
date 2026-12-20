"""CNN-LSTM: a 1D CNN encodes each 1 s sub-window, an LSTM tracks how the rhythm evolves across them."""

from __future__ import annotations

import torch
from torch import nn


class CNNLSTM(nn.Module):
    def __init__(self, n_channels: int = 18, n_samples: int = 512, fs: int = 128, hidden: int = 64,
                 dropout: float = 0.3):
        super().__init__()
        self.sub = fs  # 1 s sub-windows
        self.steps = n_samples // self.sub
        self.encoder = nn.Sequential(
            nn.Conv1d(n_channels, 32, 7, padding=3), nn.BatchNorm1d(32), nn.ReLU(), nn.MaxPool1d(2),
            nn.Conv1d(32, 64, 7, padding=3), nn.BatchNorm1d(64), nn.ReLU(), nn.MaxPool1d(2),
            nn.Conv1d(64, 64, 5, padding=2), nn.BatchNorm1d(64), nn.ReLU(),
            nn.AdaptiveAvgPool1d(1),
        )
        self.lstm = nn.LSTM(64, hidden, batch_first=True)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(hidden, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # x: (B, C, T)
        b, c, _ = x.shape
        x = x[..., : self.steps * self.sub].reshape(b, c, self.steps, self.sub).permute(0, 2, 1, 3)
        z = self.encoder(x.reshape(b * self.steps, c, self.sub)).reshape(b, self.steps, -1)
        out, _ = self.lstm(z)
        return self.head(out[:, -1]).squeeze(-1)
