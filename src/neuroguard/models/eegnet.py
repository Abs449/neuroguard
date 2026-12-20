"""EEGNet (Lawhern et al., 2018), adapted for binary seizure detection.

Compact (about 3k parameters for 18 x 512 input), which makes it a good fit for INT8 edge deployment.
"""

from __future__ import annotations

import torch
from torch import nn


class EEGNet(nn.Module):
    def __init__(self, n_channels: int = 18, n_samples: int = 512, fs: int = 128, f1: int = 8, d: int = 2,
                 f2: int = 16, dropout: float = 0.25):
        super().__init__()
        k1 = fs // 2
        self.block1 = nn.Sequential(
            nn.Conv2d(1, f1, (1, k1), padding=(0, k1 // 2), bias=False),
            nn.BatchNorm2d(f1),
            nn.Conv2d(f1, f1 * d, (n_channels, 1), groups=f1, bias=False),  # spatial (depthwise) filter
            nn.BatchNorm2d(f1 * d),
            nn.ELU(),
            nn.AvgPool2d((1, 4)),
            nn.Dropout(dropout),
        )
        self.block2 = nn.Sequential(
            nn.Conv2d(f1 * d, f1 * d, (1, 16), padding=(0, 8), groups=f1 * d, bias=False),  # separable conv
            nn.Conv2d(f1 * d, f2, 1, bias=False),
            nn.BatchNorm2d(f2),
            nn.ELU(),
            nn.AvgPool2d((1, 8)),
            nn.Dropout(dropout),
        )
        with torch.no_grad():
            n_flat = self.block2(self.block1(torch.zeros(1, 1, n_channels, n_samples))).numel()
        self.head = nn.Linear(n_flat, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # x: (B, C, T)
        z = self.block2(self.block1(x.unsqueeze(1)))
        return self.head(z.flatten(1)).squeeze(-1)
