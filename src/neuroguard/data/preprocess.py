"""Turn raw CHB-MIT EDF files into filtered, resampled, normalised signals.

Steps per recording: pick the 18 common bipolar channels -> 0.5-40 Hz band-pass -> 60 Hz notch ->
resample to 128 Hz -> per-channel robust z-score -> save float16 ``.npy``.
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import numpy as np

from neuroguard.config import add_config_arg, config_from_args
from neuroguard.data.channels import match_channels
from neuroguard.data.store import PatientMeta, Recording, save_meta
from neuroguard.data.summary import parse_summary_file

log = logging.getLogger("neuroguard.preprocess")


def robust_zscore(x: np.ndarray) -> np.ndarray:
    """Per-channel z-score using median / IQR so artefacts do not dominate the scale."""
    med = np.median(x, axis=1, keepdims=True)
    q75, q25 = np.percentile(x, [75, 25], axis=1, keepdims=True)
    scale = (q75 - q25) / 1.349
    scale[scale < 1e-8] = 1.0
    return np.clip((x - med) / scale, -20, 20)


def filter_signal(x: np.ndarray, fs: float, bandpass: tuple[float, float], notch: float | None,
                  target_fs: float) -> np.ndarray:
    """Band-pass, notch and resample a (channels, samples) array with MNE's filtering routines."""
    import mne

    x = x.astype(np.float64)
    x = mne.filter.filter_data(x, fs, bandpass[0], bandpass[1], verbose="ERROR")
    if notch and notch < fs / 2:
        x = mne.filter.notch_filter(x, fs, freqs=[notch], verbose="ERROR")
    if target_fs and abs(target_fs - fs) > 1e-6:
        x = mne.filter.resample(x, up=target_fs, down=fs, verbose="ERROR")
    return x


def process_edf(path: Path, cfg: dict) -> np.ndarray | None:
    import mne

    raw = mne.io.read_raw_edf(path, preload=False, verbose="ERROR")
    picks = match_channels(raw.ch_names, cfg["signal"]["channels"])
    if picks is None:
        log.warning("skip %s: missing one of the standard bipolar channels", path.name)
        return None
    data = raw.get_data(picks=picks) * 1e6  # volts -> microvolts
    x = filter_signal(data, raw.info["sfreq"], tuple(cfg["signal"]["bandpass"]), cfg["signal"]["notch"],
                      cfg["signal"]["target_fs"])
    return robust_zscore(x).astype(np.float16)


def process_patient(patient: str, cfg: dict) -> PatientMeta | None:
    raw_dir = Path(cfg["paths"]["raw_dir"]) / patient
    out_dir = Path(cfg["paths"]["processed_dir"]) / patient
    summary = parse_summary_file(raw_dir / f"{patient}-summary.txt")
    recordings = []
    for edf in sorted(raw_dir.glob("*.edf")):
        out_file = out_dir / f"{edf.stem}.npy"
        if out_file.exists():
            n = np.load(out_file, mmap_mode="r").shape[1]
        else:
            x = process_edf(edf, cfg)
            if x is None:
                continue
            out_dir.mkdir(parents=True, exist_ok=True)
            np.save(out_file, x)
            n = x.shape[1]
        recordings.append(Recording(edf.stem, int(n), summary.get(edf.name, [])))
        log.info("%s: %.1f min, %d seizures", edf.name, n / cfg["signal"]["target_fs"] / 60,
                 len(summary.get(edf.name, [])))
    if not recordings:
        return None
    meta = PatientMeta(patient, float(cfg["signal"]["target_fs"]), list(cfg["signal"]["channels"]), recordings)
    save_meta(meta, out_dir)
    return meta


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    add_config_arg(parser)
    parser.add_argument("--patients", nargs="*", default=None, help="Default: every folder in raw_dir")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    cfg = config_from_args(args)
    raw_dir = Path(cfg["paths"]["raw_dir"])
    patients = args.patients or sorted(p.name for p in raw_dir.iterdir() if p.is_dir())
    for patient in patients:
        meta = process_patient(patient, cfg)
        if meta:
            print(f"{patient}: {len(meta.recordings)} recordings, {meta.hours:.1f} h, {meta.n_seizures} seizures")


if __name__ == "__main__":
    main()
