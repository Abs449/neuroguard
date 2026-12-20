"""Turn a stream of window probabilities into alarms.

The SAME class is used by offline evaluation and by the live FastAPI service, so the numbers in the
results table describe exactly what the dashboard does.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass


@dataclass
class AlarmConfig:
    threshold: float = 0.5
    smooth_windows: int = 5
    consecutive: int = 3
    refractory_s: float = 60.0

    @classmethod
    def from_cfg(cls, cfg: dict) -> AlarmConfig:
        a = cfg["alarm"]
        return cls(a["threshold"], a["smooth_windows"], a["consecutive"], a["refractory_s"])


class AlarmState:
    """Moving-average smoothing + N-consecutive rule + refractory period."""

    def __init__(self, cfg: AlarmConfig):
        self.cfg = cfg
        self.buf: deque[float] = deque(maxlen=max(cfg.smooth_windows, 1))
        self.run = 0
        self.last_alarm_t = -1e18

    def reset(self) -> None:
        self.buf.clear()
        self.run = 0
        self.last_alarm_t = -1e18

    def update(self, prob: float, t: float) -> tuple[float, bool]:
        """Feed one window probability at time ``t`` (window end, seconds). Returns (smoothed, alarm)."""
        self.buf.append(float(prob))
        smoothed = sum(self.buf) / len(self.buf)
        self.run = self.run + 1 if smoothed >= self.cfg.threshold else 0
        alarm = self.run >= self.cfg.consecutive and (t - self.last_alarm_t) >= self.cfg.refractory_s
        if alarm:
            self.last_alarm_t = t
        return smoothed, alarm


def alarms_for_sequence(probs, times, cfg: AlarmConfig) -> list[float]:
    state = AlarmState(cfg)
    return [t for p, t in zip(probs, times, strict=True) if state.update(p, t)[1]]
