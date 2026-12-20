"""On-disk format for processed recordings.

``<processed_dir>/<patient>/meta.json`` describes every recording; each recording's signal is stored as
``<name>.npy`` with shape ``(channels, samples)`` in float16, so it can be memory-mapped and sliced into
windows without ever duplicating data on disk.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np


@dataclass
class Recording:
    name: str
    n_samples: int
    seizures: list[tuple[float, float]] = field(default_factory=list)  # seconds from file start


@dataclass
class PatientMeta:
    patient: str
    fs: float
    channels: list[str]
    recordings: list[Recording]

    @property
    def hours(self) -> float:
        return sum(r.n_samples for r in self.recordings) / self.fs / 3600

    @property
    def n_seizures(self) -> int:
        return sum(len(r.seizures) for r in self.recordings)


def save_meta(meta: PatientMeta, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "meta.json", "w", encoding="utf-8") as fh:
        json.dump(asdict(meta), fh, indent=2)


def load_meta(patient_dir: Path) -> PatientMeta:
    with open(patient_dir / "meta.json", encoding="utf-8") as fh:
        raw = json.load(fh)
    recs = [Recording(r["name"], r["n_samples"], [tuple(s) for s in r["seizures"]]) for r in raw["recordings"]]
    return PatientMeta(raw["patient"], raw["fs"], raw["channels"], recs)


def load_signal(patient_dir: Path, name: str, mmap: bool = True) -> np.ndarray:
    return np.load(patient_dir / f"{name}.npy", mmap_mode="r" if mmap else None)


def list_patients(processed_dir: Path) -> list[str]:
    return sorted(p.name for p in Path(processed_dir).iterdir() if (p / "meta.json").exists())
