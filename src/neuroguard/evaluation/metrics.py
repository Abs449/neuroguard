"""Event-level (clinical) and window-level metrics for seizure detection."""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score

from neuroguard.evaluation.alarm import AlarmConfig, alarms_for_sequence


@dataclass
class RecordingScores:
    """Window probabilities for one recording, at a fixed hop. ``times`` = window END time in seconds."""
    name: str
    times: np.ndarray
    probs: np.ndarray
    labels: np.ndarray            # window-level ground truth (for F1 / AUC)
    seizures: list[tuple[float, float]]
    duration_s: float


@dataclass
class EventMetrics:
    n_seizures: int
    n_detected: int
    sensitivity: float
    false_alarms: int
    hours_interictal: float
    fa_per_hour: float
    median_latency_s: float
    latencies_s: list[float]

    def as_dict(self) -> dict:
        return asdict(self)


def event_metrics(recs: list[RecordingScores], cfg: AlarmConfig, tolerance_s: float = 30.0) -> EventMetrics:
    n_sz = n_det = n_fa = 0
    latencies: list[float] = []
    interictal_s = 0.0
    for r in recs:
        alarms = alarms_for_sequence(r.probs, r.times, cfg)
        sz_time = sum(e - s for s, e in r.seizures)
        interictal_s += max(r.duration_s - sz_time, 0.0)
        used = set()
        for s, e in r.seizures:
            n_sz += 1
            hits = [a for a in alarms if s <= a <= e + tolerance_s]
            if hits:
                n_det += 1
                latencies.append(hits[0] - s)
                used.update(hits)
        n_fa += sum(1 for a in alarms if a not in used and not any(s <= a <= e + tolerance_s for s, e in r.seizures))
    hours = interictal_s / 3600
    return EventMetrics(
        n_seizures=n_sz,
        n_detected=n_det,
        sensitivity=n_det / n_sz if n_sz else float("nan"),
        false_alarms=n_fa,
        hours_interictal=hours,
        fa_per_hour=n_fa / hours if hours > 0 else float("nan"),
        median_latency_s=float(np.median(latencies)) if latencies else float("nan"),
        latencies_s=[float(x) for x in latencies],
    )


def window_metrics(recs: list[RecordingScores], threshold: float = 0.5) -> dict:
    y = np.concatenate([r.labels for r in recs])
    p = np.concatenate([r.probs for r in recs])
    out = {"n_windows": int(len(y)), "n_ictal": int(y.sum())}
    out["f1"] = float(f1_score(y, p >= threshold, zero_division=0))
    if 0 < y.sum() < len(y):
        out["auroc"] = float(roc_auc_score(y, p))
        out["auprc"] = float(average_precision_score(y, p))
    else:
        out["auroc"] = out["auprc"] = float("nan")
    return out


def tune_threshold(recs: list[RecordingScores], cfg: AlarmConfig, target_fa_per_h: float,
                   tolerance_s: float = 30.0, grid: np.ndarray | None = None) -> float:
    """Highest sensitivity with FA/h <= target; ties broken by fewer false alarms."""
    grid = grid if grid is not None else np.round(np.arange(0.2, 0.96, 0.05), 2)
    best = (float("-inf"), float("-inf"), cfg.threshold)
    for thr in grid:
        m = event_metrics(recs, AlarmConfig(float(thr), cfg.smooth_windows, cfg.consecutive, cfg.refractory_s),
                          tolerance_s)
        fa = m.fa_per_hour if not np.isnan(m.fa_per_hour) else 0.0
        sens = m.sensitivity if not np.isnan(m.sensitivity) else 0.0
        ok = fa <= target_fa_per_h
        key = (sens if ok else -1.0 + sens * 1e-3 - fa * 1e-3, -fa)
        if key > best[:2]:
            best = (key[0], key[1], float(thr))
    return best[2]
