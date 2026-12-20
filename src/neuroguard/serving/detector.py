"""Streaming detector: ring buffer -> ONNX Runtime -> alarm logic -> event tracking."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import onnxruntime as ort

from neuroguard.evaluation.alarm import AlarmConfig, AlarmState


class OnnxModel:
    def __init__(self, info_path: str | Path, prefer: str = "int8", threads: int = 1):
        info_path = Path(info_path)
        self.info = json.loads(info_path.read_text())
        file = self.info.get(prefer) or self.info.get("fp32")
        self.path = info_path.parent / file
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = threads
        self.sess = ort.InferenceSession(str(self.path), opts, providers=["CPUExecutionProvider"])
        self.channels: list[str] = self.info["channels"]
        self.fs: float = float(self.info["fs"])
        self.n_samples: int = int(self.info["n_samples"])
        a = self.info["alarm"]
        self.alarm = AlarmConfig(float(self.info["threshold"]), int(a["smooth_windows"]), int(a["consecutive"]),
                                 float(a["refractory_s"]))

    def predict(self, x: np.ndarray) -> np.ndarray:
        """x: (B, C, T) float32 -> probabilities (B,)."""
        logits = self.sess.run(None, {"eeg": np.ascontiguousarray(x, dtype=np.float32)})[0]
        return 1.0 / (1.0 + np.exp(-logits.reshape(-1)))

    def channel_importance(self, window: np.ndarray) -> list[tuple[str, float]]:
        """Occlusion: how much the seizure probability drops when each channel is zeroed out."""
        c = window.shape[0]
        batch = np.repeat(window[None], c + 1, axis=0).astype(np.float32)
        for i in range(c):
            batch[i + 1, i] = 0.0
        p = self.predict(batch)
        drop = np.clip(p[0] - p[1:], 0, None)
        order = np.argsort(drop)[::-1]
        return [(self.channels[i], round(float(drop[i]), 4)) for i in order]


@dataclass
class Event:
    start_t: float
    alarm_t: float
    end_t: float | None = None
    peak_prob: float = 0.0
    top_channels: list[str] = field(default_factory=list)


@dataclass
class ScoreUpdate:
    t: float
    prob: float
    smoothed: float
    alarm: bool
    event_closed: Event | None = None


class StreamingDetector:
    """Feed raw chunks of (C, n) samples; get a score every ``hop_s`` seconds."""

    def __init__(self, model: OnnxModel, hop_s: float = 1.0, event_end_s: float = 10.0):
        self.model = model
        self.hop = int(round(hop_s * model.fs))
        self.win = model.n_samples
        self.buf = np.zeros((len(model.channels), self.win), dtype=np.float32)
        self.filled = 0
        self.since_hop = 0
        self.samples_seen = 0
        self.state = AlarmState(model.alarm)
        self.event_end_s = event_end_s
        self.current: Event | None = None
        self.below_since: float | None = None
        self.events: list[Event] = []

    def push(self, chunk: np.ndarray) -> list[ScoreUpdate]:
        updates = []
        n = chunk.shape[1]
        pos = 0
        while pos < n:
            take = min(n - pos, self.hop - self.since_hop)
            part = chunk[:, pos : pos + take]
            self.buf = np.roll(self.buf, -take, axis=1)
            self.buf[:, -take:] = part
            self.filled = min(self.win, self.filled + take)
            self.since_hop += take
            self.samples_seen += take
            pos += take
            if self.since_hop >= self.hop:
                self.since_hop = 0
                if self.filled >= self.win:
                    updates.append(self._score(self.samples_seen / self.model.fs))
        return updates

    def _score(self, t: float) -> ScoreUpdate:
        prob = float(self.model.predict(self.buf[None])[0])
        smoothed, alarm = self.state.update(prob, t)
        closed = None
        if alarm and self.current is None:
            top = [c for c, _ in self.model.channel_importance(self.buf)[:3]]
            self.current = Event(start_t=t - self.win / self.model.fs, alarm_t=t, top_channels=top)
        if self.current is not None:
            self.current.peak_prob = max(self.current.peak_prob, prob)
            if smoothed < self.model.alarm.threshold:
                self.below_since = self.below_since if self.below_since is not None else t
                if t - self.below_since >= self.event_end_s:
                    self.current.end_t = self.below_since
                    closed, self.current, self.below_since = self.current, None, None
                    self.events.append(closed)
            else:
                self.below_since = None
        return ScoreUpdate(t, prob, smoothed, alarm, closed)

    def close(self, t: float) -> None:
        if self.current is not None:
            self.current.end_t = t
            self.events.append(self.current)
            self.current = None
