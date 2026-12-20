"""SQLite event log: one row per session, one row per detected event."""

from __future__ import annotations

import json
import sqlite3
import time
from pathlib import Path

SCHEMA = """
CREATE TABLE IF NOT EXISTS sessions (
  id INTEGER PRIMARY KEY AUTOINCREMENT, source TEXT, model TEXT, threshold REAL,
  started_at REAL, ended_at REAL, duration_s REAL, annotated TEXT, scores TEXT
);
CREATE TABLE IF NOT EXISTS events (
  id INTEGER PRIMARY KEY AUTOINCREMENT, session_id INTEGER, start_t REAL, alarm_t REAL, end_t REAL,
  peak_prob REAL, top_channels TEXT
);
"""


class EventLog:
    def __init__(self, path: str | Path):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(str(path), check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        self.conn.executescript(SCHEMA)

    def start_session(self, source: str, model: str, threshold: float, annotated: list) -> int:
        cur = self.conn.execute(
            "INSERT INTO sessions (source, model, threshold, started_at, annotated) VALUES (?,?,?,?,?)",
            (source, model, threshold, time.time(), json.dumps(annotated)),
        )
        self.conn.commit()
        return int(cur.lastrowid)

    def add_event(self, session_id: int, ev) -> None:
        self.conn.execute(
            "INSERT INTO events (session_id, start_t, alarm_t, end_t, peak_prob, top_channels) VALUES (?,?,?,?,?,?)",
            (session_id, ev.start_t, ev.alarm_t, ev.end_t, ev.peak_prob, json.dumps(ev.top_channels)),
        )
        self.conn.commit()

    def end_session(self, session_id: int, duration_s: float, scores: list[tuple[float, float]]) -> None:
        self.conn.execute("UPDATE sessions SET ended_at=?, duration_s=?, scores=? WHERE id=?",
                          (time.time(), duration_s, json.dumps(scores), session_id))
        self.conn.commit()

    def session(self, session_id: int) -> dict | None:
        row = self.conn.execute("SELECT * FROM sessions WHERE id=?", (session_id,)).fetchone()
        if row is None:
            return None
        events = self.conn.execute("SELECT * FROM events WHERE session_id=? ORDER BY alarm_t", (session_id,)).fetchall()
        out = dict(row)
        out["annotated"] = json.loads(out["annotated"] or "[]")
        out["scores"] = json.loads(out["scores"] or "[]")
        out["events"] = [{**dict(e), "top_channels": json.loads(e["top_channels"])} for e in events]
        return out

    def sessions(self, limit: int = 20) -> list[dict]:
        rows = self.conn.execute(
            "SELECT s.id, s.source, s.model, s.started_at, s.duration_s, COUNT(e.id) AS n_events FROM sessions s "
            "LEFT JOIN events e ON e.session_id = s.id GROUP BY s.id ORDER BY s.id DESC LIMIT ?", (limit,)
        ).fetchall()
        return [dict(r) for r in rows]
