"""Loading processed patients into memory and scoring whole recordings with any model."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from neuroguard.data.store import PatientMeta, load_meta, load_signal
from neuroguard.data.windows import WindowIndex, ictal_fraction, stream_windows, training_windows
from neuroguard.evaluation.metrics import RecordingScores

PredictFn = Callable[[np.ndarray], np.ndarray]  # (B, C, T) float32 -> (B,) probabilities


@dataclass
class PatientWindows:
    """Training windows of one patient, materialised as float16 (n, C, T)."""
    patient: str
    x: np.ndarray
    y: np.ndarray


def load_patient_windows(patient_dir: Path, cfg: dict, seed: int = 0) -> PatientWindows:
    meta = load_meta(patient_dir)
    idx = training_windows(meta, cfg, np.random.default_rng(seed))
    win = int(round(cfg["windows"]["length_s"] * meta.fs))
    x = np.empty((len(idx), len(meta.channels), win), dtype=np.float16)
    for ri in np.unique(idx.rec):
        sig = load_signal(patient_dir, meta.recordings[ri].name)
        for j in np.flatnonzero(idx.rec == ri):
            s = idx.start[j]
            x[j] = sig[:, s : s + win]
    return PatientWindows(meta.patient, x, idx.label.astype(np.float32))


def iter_stream_windows(sig: np.ndarray, starts: np.ndarray, win: int, batch: int):
    for i in range(0, len(starts), batch):
        chunk = starts[i : i + batch]
        yield np.stack([np.asarray(sig[:, s : s + win], dtype=np.float32) for s in chunk])


def score_patient(predict: PredictFn, patient_dir: Path, cfg: dict, batch: int = 512,
                  meta: PatientMeta | None = None) -> list[RecordingScores]:
    """Slide a 4 s window with the evaluation hop over every recording of a patient."""
    meta = meta or load_meta(patient_dir)
    w = cfg["windows"]
    win = int(round(w["length_s"] * meta.fs))
    out = []
    for rec in meta.recordings:
        sig = load_signal(patient_dir, rec.name)
        starts = stream_windows(rec.n_samples, meta.fs, w["length_s"], w["eval_hop_s"])
        if len(starts) == 0:
            continue
        probs = np.concatenate([predict(xb) for xb in iter_stream_windows(sig, starts, win, batch)])
        start_s = starts / meta.fs
        labels = (ictal_fraction(start_s, w["length_s"], rec.seizures) >= w["ictal_overlap"]).astype(int)
        out.append(RecordingScores(rec.name, start_s + w["length_s"], probs, labels, rec.seizures,
                                   rec.n_samples / meta.fs))
    return out


__all__ = ["PatientWindows", "WindowIndex", "load_patient_windows", "score_patient"]
