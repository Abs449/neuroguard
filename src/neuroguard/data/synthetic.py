"""Synthetic EEG with seizure-like events, in the same processed format as CHB-MIT.

Used by the tests, CI, and the out-of-the-box demo. It is NOT real EEG: background activity is
1/f noise plus an alpha rhythm, and "seizures" are evolving high-amplitude 3-8 Hz rhythmic discharges
with harmonics on a focal group of channels. Good enough to exercise every part of the pipeline.

    neuroguard-synthetic --patients 4 --hours 0.5 --out data/synthetic
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from neuroguard.config import load_config
from neuroguard.data.preprocess import robust_zscore
from neuroguard.data.store import PatientMeta, Recording, save_meta


def _pink_noise(rng: np.random.Generator, n_ch: int, n: int) -> np.ndarray:
    white = rng.standard_normal((n_ch, n))
    spec = np.fft.rfft(white, axis=1)
    f = np.arange(spec.shape[1])
    f[0] = 1
    return np.fft.irfft(spec / np.sqrt(f), n=n, axis=1)


def synth_recording(rng: np.random.Generator, n_ch: int, fs: float, seconds: float,
                    seizures: list[tuple[float, float]]) -> np.ndarray:
    n = int(seconds * fs)
    t = np.arange(n) / fs
    x = _pink_noise(rng, n_ch, n)
    x /= x.std(axis=1, keepdims=True)
    alpha_amp = 0.6 * (1 + 0.3 * np.sin(2 * np.pi * 0.05 * t))
    x += alpha_amp * np.sin(2 * np.pi * rng.uniform(9, 11) * t + rng.uniform(0, 2 * np.pi, (n_ch, 1)))
    # Sparse eye-blink / movement artefacts so the classifier cannot just threshold amplitude.
    for _ in range(int(seconds / 60)):
        c = int(rng.integers(0, n - int(fs)))
        x[:4, c : c + int(fs / 2)] += rng.uniform(3, 6) * np.hanning(int(fs / 2))
    for s, e in seizures:
        i0, i1 = int(s * fs), min(int(e * fs), n)
        if i1 <= i0:
            continue
        tt = t[i0:i1] - s
        dur = e - s
        freq = 7 - 4 * tt / dur  # discharge slows from 7 Hz to 3 Hz, as many real seizures do
        phase = 2 * np.pi * np.cumsum(freq) / fs
        wave = np.sin(phase) + 0.5 * np.sin(2 * phase) + 0.25 * np.sin(3 * phase)
        env = np.minimum(1, np.minimum(tt, dur - tt) / 5) * rng.uniform(3, 5)
        focus = rng.choice(n_ch, size=max(3, n_ch // 3), replace=False)
        x[focus, i0:i1] += env * wave
    return x


def make_patient(patient: str, out_dir: Path, rng: np.random.Generator, n_recordings: int = 2,
                 minutes: float = 15.0, fs: float = 128.0, n_ch: int = 18, seizures_per_rec: int = 1,
                 channels: list[str] | None = None) -> PatientMeta:
    pdir = out_dir / patient
    pdir.mkdir(parents=True, exist_ok=True)
    recs = []
    seconds = minutes * 60
    for r in range(n_recordings):
        sz = []
        for k in range(seizures_per_rec):
            seg = seconds / seizures_per_rec
            start = float(rng.uniform(k * seg + 0.2 * seg, k * seg + 0.6 * seg))
            sz.append((round(start), round(start + rng.uniform(30, 90))))
        x = robust_zscore(synth_recording(rng, n_ch, fs, seconds, sz)).astype(np.float16)
        name = f"{patient}_{r + 1:02d}"
        np.save(pdir / f"{name}.npy", x)
        recs.append(Recording(name, x.shape[1], sz))
    chans = channels or [f"CH{i}" for i in range(n_ch)]
    meta = PatientMeta(patient, fs, chans, recs)
    save_meta(meta, pdir)
    return meta


def make_dataset(out_dir: Path, n_patients: int = 4, n_recordings: int = 2, minutes: float = 15.0,
                 seed: int = 0) -> list[PatientMeta]:
    cfg = load_config()
    rng = np.random.default_rng(seed)
    return [
        make_patient(f"syn{i + 1:02d}", out_dir, rng, n_recordings, minutes, float(cfg["signal"]["target_fs"]),
                     len(cfg["signal"]["channels"]), channels=cfg["signal"]["channels"])
        for i in range(n_patients)
    ]


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", default="data/synthetic")
    parser.add_argument("--patients", type=int, default=4)
    parser.add_argument("--recordings", type=int, default=2)
    parser.add_argument("--minutes", type=float, default=15.0)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)
    metas = make_dataset(Path(args.out), args.patients, args.recordings, args.minutes, args.seed)
    for m in metas:
        print(f"{m.patient}: {len(m.recordings)} recordings, {m.hours:.2f} h, {m.n_seizures} seizures")


if __name__ == "__main__":
    main()
