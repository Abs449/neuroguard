"""Handcrafted EEG features for the XGBoost baseline (vectorised over windows and channels).

Per channel: 5 absolute band powers, 5 relative band powers, line length, variance, 3 Hjorth parameters
(activity is the variance), zero-crossing rate, spectral entropy, permutation entropy -> 16 features.
18 channels x 16 = 288 features per window.
"""

from __future__ import annotations

import math
from itertools import permutations

import numpy as np
from scipy.signal import welch

BANDS = {"delta": (0.5, 4), "theta": (4, 8), "alpha": (8, 13), "beta": (13, 30), "gamma": (30, 40)}
PER_CHANNEL = (
    [f"pow_{b}" for b in BANDS]
    + [f"rel_{b}" for b in BANDS]
    + ["line_length", "variance", "hjorth_mobility", "hjorth_complexity", "zero_cross", "spec_entropy", "perm_entropy"]
)


def feature_names(channels: list[str]) -> list[str]:
    return [f"{ch}:{f}" for ch in channels for f in PER_CHANNEL]


def _perm_entropy(x: np.ndarray, order: int = 3, delay: int = 1) -> np.ndarray:
    """Normalised permutation entropy along the last axis (vectorised)."""
    n = x.shape[-1] - (order - 1) * delay
    emb = np.stack([x[..., i * delay : i * delay + n] for i in range(order)], axis=-1)
    ranks = np.argsort(emb, axis=-1)
    codes = np.zeros(ranks.shape[:-1], dtype=np.int64)
    for i in range(order):
        codes = codes * order + ranks[..., i]
    lut = {sum(p[i] * order ** (order - 1 - i) for i in range(order)): k for k, p in enumerate(permutations(range(order)))}
    mapping = np.zeros(order**order, dtype=np.int64)
    for code, k in lut.items():
        mapping[code] = k
    idx = mapping[codes]
    counts = np.stack([(idx == k).sum(-1) for k in range(math.factorial(order))], axis=-1).astype(float)
    p = counts / counts.sum(-1, keepdims=True)
    with np.errstate(divide="ignore", invalid="ignore"):
        h = -np.nansum(np.where(p > 0, p * np.log2(p), 0), axis=-1)
    return h / np.log2(math.factorial(order))


def extract_features(windows: np.ndarray, fs: float) -> np.ndarray:
    """``windows``: (n_windows, channels, samples) -> (n_windows, channels * 16) float32."""
    x = np.asarray(windows, dtype=np.float32)
    n, c, t = x.shape
    freqs, psd = welch(x, fs=fs, nperseg=min(t, int(fs * 2)), axis=-1)
    in_range = (freqs >= 0.5) & (freqs <= 40)
    total = psd[..., in_range].sum(-1) + 1e-12
    pows = np.stack([psd[..., (freqs >= lo) & (freqs < hi)].sum(-1) for lo, hi in BANDS.values()], axis=-1)
    rel = pows / total[..., None]
    p = psd[..., in_range] / total[..., None]
    spec_ent = -(p * np.log2(p + 1e-12)).sum(-1) / np.log2(p.shape[-1])

    d1 = np.diff(x, axis=-1)
    d2 = np.diff(d1, axis=-1)
    var0 = x.var(-1) + 1e-12
    var1 = d1.var(-1) + 1e-12
    var2 = d2.var(-1) + 1e-12
    mobility = np.sqrt(var1 / var0)
    complexity = np.sqrt(var2 / var1) / mobility
    line_length = np.abs(d1).mean(-1)
    centred = x - x.mean(-1, keepdims=True)
    zero_cross = (np.diff(np.signbit(centred), axis=-1)).mean(-1)
    perm = _perm_entropy(x[..., ::2])  # decimate for speed; ordinal patterns are robust to it

    feats = np.concatenate(
        [np.log10(pows + 1e-12), rel,
         np.stack([line_length, np.log10(var0), mobility, complexity, zero_cross, spec_ent, perm], axis=-1)],
        axis=-1,
    )
    return feats.reshape(n, c * len(PER_CHANNEL)).astype(np.float32)
