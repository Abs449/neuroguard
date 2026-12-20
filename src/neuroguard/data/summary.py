"""Parse CHB-MIT ``chbNN-summary.txt`` files into seizure annotations."""

from __future__ import annotations

import re
from pathlib import Path

_FILE_RE = re.compile(r"^File Name:\s*(\S+\.edf)", re.IGNORECASE)
_START_RE = re.compile(r"^Seizure(?:\s+\d+)?\s+Start Time:\s*(\d+)\s*seconds", re.IGNORECASE)
_END_RE = re.compile(r"^Seizure(?:\s+\d+)?\s+End Time:\s*(\d+)\s*seconds", re.IGNORECASE)


def parse_summary_text(text: str) -> dict[str, list[tuple[float, float]]]:
    """Return ``{edf_file_name: [(start_s, end_s), ...]}`` for every file in a summary."""
    seizures: dict[str, list[tuple[float, float]]] = {}
    current: str | None = None
    pending_start: float | None = None
    for raw in text.splitlines():
        line = raw.strip()
        if m := _FILE_RE.match(line):
            current = m.group(1)
            seizures.setdefault(current, [])
            pending_start = None
        elif (m := _START_RE.match(line)) and current:
            pending_start = float(m.group(1))
        elif (m := _END_RE.match(line)) and current and pending_start is not None:
            seizures[current].append((pending_start, float(m.group(1))))
            pending_start = None
    return seizures


def parse_summary_file(path: str | Path) -> dict[str, list[tuple[float, float]]]:
    return parse_summary_text(Path(path).read_text(encoding="utf-8", errors="ignore"))
