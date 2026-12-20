"""EEG sources for live sessions: synthetic generator, processed-file replay, and LSL inlet."""

from __future__ import annotations

import time
from collections.abc import Iterator
from pathlib import Path

import numpy as np

from neuroguard.data.store import load_meta, load_signal


class Source:
    fs: float
    channels: list[str]
    seizures: list[tuple[float, float]] = []
    name: str = "source"
    duration_s: float | None = None

    def chunks(self, chunk_s: float) -> Iterator[np.ndarray]:
        raise NotImplementedError


class ArraySource(Source):
    """Replays a (C, N) array chunk by chunk (pacing is done by the session runner)."""

    def __init__(self, x: np.ndarray, fs: float, channels: list[str], seizures=None, name="array",
                 start_s: float = 0.0, loop: bool = False):
        self.x, self.fs, self.channels = x, fs, channels
        self.seizures = [tuple(s) for s in (seizures or [])]
        self.name, self.loop = name, loop
        self.start = int(start_s * fs)
        self.duration_s = None if loop else (x.shape[1] - self.start) / fs
        self.offset_s = start_s

    def chunks(self, chunk_s: float) -> Iterator[np.ndarray]:
        step = max(int(chunk_s * self.fs), 1)
        pos = self.start
        while True:
            if pos >= self.x.shape[1]:
                if not self.loop:
                    return
                pos = 0
            yield np.asarray(self.x[:, pos : pos + step], dtype=np.float32)
            pos += step


def synthetic_source(channels: list[str], fs: float, seed: int = 7) -> ArraySource:
    """10 minutes of synthetic EEG with three seizures, looped forever. Clearly labelled as synthetic."""
    from neuroguard.data.preprocess import robust_zscore
    from neuroguard.data.synthetic import synth_recording

    seizures = [(95.0, 150.0), (300.0, 370.0), (480.0, 525.0)]
    x = robust_zscore(synth_recording(np.random.default_rng(seed), len(channels), fs, 600, seizures))
    return ArraySource(x.astype(np.float32), fs, channels, seizures, name="synthetic demo", loop=True)


def file_source(data_dir: Path, patient: str, recording: str, start_s: float = 0.0) -> ArraySource:
    meta = load_meta(data_dir / patient)
    rec = next(r for r in meta.recordings if r.name == recording)
    sig = load_signal(data_dir / patient, recording)
    return ArraySource(sig, meta.fs, meta.channels, rec.seizures, name=f"{patient}/{recording}", start_s=start_s)


class LSLSource(Source):
    """Pulls EEG from a Lab Streaming Layer outlet (e.g. ``neuroguard-replay`` or a real headset bridge)."""

    def __init__(self, stream_name: str = "NeuroGuardEEG", timeout: float = 10.0):
        from pylsl import StreamInlet, resolve_byprop

        streams = resolve_byprop("name", stream_name, timeout=timeout)
        if not streams:
            raise RuntimeError(f"No LSL stream named {stream_name!r} found. Start neuroguard-replay first.")
        self.inlet = StreamInlet(streams[0], max_chunklen=32)
        info = self.inlet.info()
        self.fs = info.nominal_srate()
        self.channels = _lsl_channel_labels(info) or [f"CH{i}" for i in range(info.channel_count())]
        self.name = f"LSL:{stream_name}"

    def chunks(self, chunk_s: float) -> Iterator[np.ndarray]:
        while True:
            data, _ = self.inlet.pull_chunk(timeout=chunk_s, max_samples=int(self.fs * chunk_s * 4))
            if data:
                yield np.asarray(data, dtype=np.float32).T
            else:
                time.sleep(0.01)
                yield np.zeros((len(self.channels), 0), dtype=np.float32)


def _lsl_channel_labels(info) -> list[str]:
    labels, ch = [], info.desc().child("channels").child("channel")
    while ch.name() == "channel":
        labels.append(ch.child_value("label"))
        ch = ch.next_sibling()
    return labels
