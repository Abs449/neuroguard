"""Window indexing: map (recording, start sample) pairs to labels without copying signal data."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from neuroguard.data.store import PatientMeta


@dataclass
class WindowIndex:
    rec: np.ndarray     # index into meta.recordings
    start: np.ndarray   # start sample
    label: np.ndarray   # 1 = ictal, 0 = interictal

    def __len__(self) -> int:
        return len(self.label)

    def subset(self, mask: np.ndarray) -> WindowIndex:
        return WindowIndex(self.rec[mask], self.start[mask], self.label[mask])

    @staticmethod
    def concat(items: list[WindowIndex]) -> WindowIndex:
        return WindowIndex(*(np.concatenate([getattr(w, f) for w in items]) for f in ("rec", "start", "label")))


def ictal_fraction(starts_s: np.ndarray, win_s: float, seizures: list[tuple[float, float]]) -> np.ndarray:
    """Fraction of each window [t, t + win_s) that overlaps any seizure."""
    frac = np.zeros(len(starts_s))
    ends = starts_s + win_s
    for s, e in seizures:
        overlap = np.clip(np.minimum(ends, e) - np.maximum(starts_s, s), 0, None)
        frac += overlap / win_s
    return np.clip(frac, 0, 1)


def near_seizure(starts_s: np.ndarray, win_s: float, seizures: list[tuple[float, float]],
                 postictal_s: float) -> np.ndarray:
    """Windows that touch a seizure or fall inside its post-ictal exclusion period."""
    mask = np.zeros(len(starts_s), dtype=bool)
    for s, e in seizures:
        mask |= (starts_s + win_s > s) & (starts_s < e + postictal_s)
    return mask


def training_windows(meta: PatientMeta, cfg: dict, rng: np.random.Generator) -> WindowIndex:
    """Balanced training windows: dense ictal sampling + capped random interictal sampling."""
    w = cfg["windows"]
    fs = meta.fs
    win = int(round(w["length_s"] * fs))
    ictal, inter = [], []
    for ri, rec in enumerate(meta.recordings):
        if rec.n_samples < win:
            continue
        # Ictal: hop densely through each seizure (oversampling the minority class).
        for s, e in rec.seizures:
            hop = int(w["train_hop_ictal_s"] * fs)
            lo = max(0, int((s - w["length_s"]) * fs))
            hi = min(rec.n_samples - win, int(e * fs))
            starts = np.arange(lo, hi + 1, max(hop, 1))
            frac = ictal_fraction(starts / fs, w["length_s"], rec.seizures)
            keep = starts[frac >= w["ictal_overlap"]]
            ictal.append(WindowIndex(np.full(len(keep), ri), keep, np.ones(len(keep), dtype=np.int64)))
        # Interictal: regular grid, excluding seizures and the post-ictal period.
        starts = np.arange(0, rec.n_samples - win + 1, int(w["train_hop_interictal_s"] * fs))
        bad = near_seizure(starts / fs, w["length_s"], rec.seizures, w["postictal_exclude_s"])
        keep = starts[~bad]
        inter.append(WindowIndex(np.full(len(keep), ri), keep, np.zeros(len(keep), dtype=np.int64)))
    pos = WindowIndex.concat(ictal) if ictal else WindowIndex(*(np.zeros(0, dtype=np.int64),) * 3)
    neg = WindowIndex.concat(inter)
    cap = max(int(w["interictal_ratio"] * max(len(pos), 1)), 1)
    if len(neg) > cap:
        neg = neg.subset(np.sort(rng.choice(len(neg), cap, replace=False)))
    return WindowIndex.concat([pos, neg])


def stream_windows(n_samples: int, fs: float, length_s: float, hop_s: float) -> np.ndarray:
    """Start samples of every streaming window over a recording."""
    win = int(round(length_s * fs))
    return np.arange(0, n_samples - win + 1, int(round(hop_s * fs)))
