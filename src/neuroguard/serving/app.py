"""FastAPI service: live seizure detection over WebSocket, REST prediction, and session reports.

    neuroguard-serve --model models/demo/cnn_lstm.json --data-dir data/processed

Environment variables (used by Docker): NEUROGUARD_MODEL, NEUROGUARD_DATA_DIR, NEUROGUARD_DB.
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import os
from dataclasses import asdict
from pathlib import Path

import numpy as np
from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

from neuroguard import __version__
from neuroguard.data.store import list_patients, load_meta
from neuroguard.report.generate import render_report
from neuroguard.serving.db import EventLog
from neuroguard.serving.detector import OnnxModel, StreamingDetector
from neuroguard.serving.sources import LSLSource, Source, file_source, synthetic_source

ROOT = Path(__file__).resolve().parents[3]
DEFAULT_MODEL = ROOT / "models" / "demo" / "cnn_lstm.json"
CHUNK_S = 0.25          # granularity of streaming and of the dashboard's EEG updates
DISPLAY_FS = 64         # EEG is decimated to 64 Hz before it is sent to the browser


class StartRequest(BaseModel):
    source: str = Field("synthetic", pattern="^(synthetic|file|lsl)$")
    patient: str | None = None
    recording: str | None = None
    start_s: float = 0.0
    speed: float = Field(1.0, gt=0, le=50)
    lsl_name: str = "NeuroGuardEEG"


class PredictRequest(BaseModel):
    eeg: list[list[float]]  # (channels, samples) for one window


class Hub:
    """Fan-out of JSON messages to every connected dashboard."""

    def __init__(self):
        self.clients: set[asyncio.Queue] = set()

    def subscribe(self) -> asyncio.Queue:
        q: asyncio.Queue = asyncio.Queue(maxsize=500)
        self.clients.add(q)
        return q

    def unsubscribe(self, q: asyncio.Queue) -> None:
        self.clients.discard(q)

    def publish(self, msg: dict) -> None:
        for q in list(self.clients):
            with contextlib.suppress(asyncio.QueueFull):
                q.put_nowait(msg)


class Session:
    def __init__(self, sid: int, source: Source, detector: StreamingDetector, speed: float):
        self.id, self.source, self.detector, self.speed = sid, source, detector, speed
        self.scores: list[tuple[float, float]] = []
        self.task: asyncio.Task | None = None
        self.t = 0.0


def create_app(model_path: str | Path | None = None, data_dir: str | Path | None = None,
               db_path: str | Path | None = None) -> FastAPI:
    model_path = Path(model_path or os.environ.get("NEUROGUARD_MODEL", DEFAULT_MODEL))
    data_dir = Path(data_dir or os.environ.get("NEUROGUARD_DATA_DIR", ROOT / "data" / "processed"))
    db_path = Path(db_path or os.environ.get("NEUROGUARD_DB", ROOT / "runs" / "neuroguard.db"))

    app = FastAPI(title="NeuroGuard", version=__version__,
                  description="Real-time EEG seizure detection API. Research prototype, not a medical device.")
    app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])
    model = OnnxModel(model_path)
    log = EventLog(db_path)
    hub = Hub()
    state: dict[str, Session | None] = {"session": None}
    model_info = {**model.info, "file": model.path.name}

    async def run_session(sess: Session) -> None:
        det, src = sess.detector, sess.source
        decim = max(int(src.fs // DISPLAY_FS), 1)
        offset = getattr(src, "offset_s", 0.0)
        hub.publish({"type": "start", "session_id": sess.id, "source": src.name, "channels": src.channels,
                     "display_fs": src.fs / decim, "threshold": model.alarm.threshold, "offset_s": offset,
                     "seizures": [[s - offset, e - offset] for s, e in src.seizures if e > offset],
                     "speed": sess.speed, "loop_s": None if src.duration_s else 600.0})
        loop = asyncio.get_running_loop()
        t_next = loop.time()
        try:
            for chunk in src.chunks(CHUNK_S):
                if chunk.shape[1] == 0:
                    await asyncio.sleep(0.01)
                    continue
                updates = det.push(chunk)
                sess.t = det.samples_seen / src.fs
                hub.publish({"type": "eeg", "t": sess.t, "data": np.round(chunk[:, ::decim], 2).tolist()})
                for u in updates:
                    sess.scores.append((round(u.t, 2), round(u.prob, 4)))
                    hub.publish({"type": "score", "t": u.t, "prob": u.prob, "smoothed": u.smoothed, "alarm": u.alarm})
                    if u.alarm and det.current is not None:
                        hub.publish({"type": "alert", "t": u.t, "prob": u.prob, "top_channels": det.current.top_channels})
                    if u.event_closed is not None:
                        log.add_event(sess.id, u.event_closed)
                        hub.publish({"type": "event", **asdict(u.event_closed)})
                if not isinstance(src, LSLSource):  # pace file / synthetic replay at speed x real time
                    t_next += CHUNK_S / sess.speed
                    await asyncio.sleep(max(0.0, t_next - loop.time()))
                else:
                    await asyncio.sleep(0)
        except asyncio.CancelledError:
            pass
        finally:
            open_event = det.current
            det.close(sess.t)
            if open_event is not None:  # an event still running when the session stopped
                log.add_event(sess.id, open_event)
            log.end_session(sess.id, sess.t, sess.scores)
            hub.publish({"type": "stop", "session_id": sess.id, "report": f"/api/reports/{sess.id}"})
            if state["session"] is sess:
                state["session"] = None

    def make_source(req: StartRequest) -> Source:
        if req.source == "synthetic":
            return synthetic_source(model.channels, model.fs)
        if req.source == "file":
            if not (req.patient and req.recording):
                raise HTTPException(400, "patient and recording are required for source=file")
            try:
                return file_source(data_dir, req.patient, req.recording, req.start_s)
            except (FileNotFoundError, StopIteration) as exc:
                raise HTTPException(404, f"recording not found: {req.patient}/{req.recording}") from exc
        try:
            return LSLSource(req.lsl_name, timeout=5)
        except Exception as exc:  # pylsl missing or stream not found
            raise HTTPException(503, str(exc)) from exc

    async def stop_current() -> int | None:
        sess = state["session"]
        if sess and sess.task:
            sess.task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await sess.task
            return sess.id
        return None

    @app.get("/api/health")
    def health():
        return {"status": "ok", "version": __version__, "model": model.path.name}

    @app.get("/api/model")
    def model_meta():
        return model_info

    @app.get("/api/recordings")
    def recordings():
        out = []
        if data_dir.exists():
            for p in list_patients(data_dir):
                meta = load_meta(data_dir / p)
                out.append({"patient": p, "recordings": [
                    {"name": r.name, "duration_s": r.n_samples / meta.fs, "seizures": r.seizures}
                    for r in meta.recordings]})
        return out

    @app.post("/api/session/start")
    async def start(req: StartRequest):
        await stop_current()
        src = make_source(req)
        if src.fs != model.fs or len(src.channels) != len(model.channels):
            raise HTTPException(400, f"source is {len(src.channels)} ch @ {src.fs} Hz but the model expects "
                                     f"{len(model.channels)} ch @ {model.fs} Hz")
        sid = log.start_session(src.name, model.path.name, model.alarm.threshold,
                                [[s - getattr(src, "offset_s", 0), e - getattr(src, "offset_s", 0)] for s, e in src.seizures])
        sess = Session(sid, src, StreamingDetector(model), req.speed)
        state["session"] = sess
        sess.task = asyncio.create_task(run_session(sess))
        return {"session_id": sid, "source": src.name}

    @app.post("/api/session/stop")
    async def stop():
        sid = await stop_current()
        return {"stopped": sid, "report": f"/api/reports/{sid}" if sid else None}

    @app.get("/api/session")
    def current():
        s = state["session"]
        return None if s is None else {"session_id": s.id, "source": s.source.name, "t": s.t,
                                       "events": len(s.detector.events) + (s.detector.current is not None)}

    @app.get("/api/sessions")
    def sessions():
        return log.sessions()

    @app.get("/api/reports/{sid}", response_class=HTMLResponse)
    def report(sid: int):
        sess = log.session(sid)
        if sess is None:
            raise HTTPException(404, "session not found")
        return render_report(sess, model_info)

    @app.post("/api/predict")
    def predict(req: PredictRequest):
        x = np.asarray(req.eeg, dtype=np.float32)
        if x.shape != (len(model.channels), model.n_samples):
            raise HTTPException(422, f"expected shape ({len(model.channels)}, {model.n_samples}), got {x.shape}")
        prob = float(model.predict(x[None])[0])
        return {"probability": prob, "seizure": prob >= model.alarm.threshold,
                "top_channels": [c for c, _ in model.channel_importance(x)[:3]]}

    @app.websocket("/ws")
    async def ws(socket: WebSocket):
        await socket.accept()
        q = hub.subscribe()
        try:
            while True:
                await socket.send_json(await q.get())
        except (WebSocketDisconnect, RuntimeError):
            pass
        finally:
            hub.unsubscribe(q)

    app.router.lifespan_context = _lifespan(stop_current)
    return app


def _lifespan(on_shutdown):
    @contextlib.asynccontextmanager
    async def lifespan(_app: FastAPI):
        yield
        await on_shutdown()

    return lifespan


def main(argv: list[str] | None = None) -> None:
    import uvicorn

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", default=None)
    parser.add_argument("--data-dir", default=None)
    parser.add_argument("--db", default=None)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args(argv)
    uvicorn.run(create_app(args.model, args.data_dir, args.db), host=args.host, port=args.port)


if __name__ == "__main__":
    main()
