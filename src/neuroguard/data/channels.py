"""Channel-name handling for the CHB-MIT bipolar montage."""

from __future__ import annotations

import re


def normalize(name: str) -> str:
    """Upper-case a channel name and strip MNE's duplicate suffixes (``T8-P8-0`` -> ``T8-P8``)."""
    name = name.strip().upper().replace(" ", "")
    name = re.sub(r"-\d+$", "", name)
    return name


def match_channels(available: list[str], wanted: list[str]) -> list[str] | None:
    """Map each wanted bipolar pair to an available raw channel name, or ``None`` if any is missing."""
    lookup: dict[str, str] = {}
    for ch in available:
        lookup.setdefault(normalize(ch), ch)
    picked = []
    for w in wanted:
        raw = lookup.get(normalize(w))
        if raw is None:
            return None
        picked.append(raw)
    return picked
