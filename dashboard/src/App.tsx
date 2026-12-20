import { useCallback, useEffect, useRef, useState } from "react";
import { apiUrl, getJson, postJson, wsUrl } from "./api";
import EEGView, { EEGBuffer } from "./components/EEGView";
import RiskChart, { Score } from "./components/RiskChart";
import type { DetectedEvent, ModelInfo, PatientRecordings, ServerMessage, SessionSummary } from "./types";

const EEG_SECONDS = 10;
const RISK_SECONDS = 180;

const fmt = (s: number) => {
  const t = Math.max(0, Math.round(s));
  return `${String(Math.floor(t / 3600)).padStart(2, "0")}:${String(Math.floor((t % 3600) / 60)).padStart(2, "0")}:${String(t % 60).padStart(2, "0")}`;
};

type Source = "synthetic" | "file" | "lsl";

export default function App() {
  const [model, setModel] = useState<ModelInfo | null>(null);
  const [recordings, setRecordings] = useState<PatientRecordings[]>([]);
  const [history, setHistory] = useState<SessionSummary[]>([]);
  const [connected, setConnected] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const [source, setSource] = useState<Source>("synthetic");
  const [patient, setPatient] = useState("");
  const [recording, setRecording] = useState("");
  const [startS, setStartS] = useState(0);
  const [speed, setSpeed] = useState(5);

  const [running, setRunning] = useState(false);
  const [sessionId, setSessionId] = useState<number | null>(null);
  const [sourceName, setSourceName] = useState("");
  const [channels, setChannels] = useState<string[]>([]);
  const [threshold, setThreshold] = useState(0.5);
  const [seizures, setSeizures] = useState<[number, number][]>([]);
  const [loopS, setLoopS] = useState<number | null>(null);
  const [t, setT] = useState(0);
  const [prob, setProb] = useState(0);
  const [smoothed, setSmoothed] = useState(0);
  const [alert, setAlert] = useState<{ t: number; prob: number; top: string[] } | null>(null);
  const [events, setEvents] = useState<DetectedEvent[]>([]);
  const [reportUrl, setReportUrl] = useState<string | null>(null);

  const eegBuf = useRef<EEGBuffer | null>(null);
  const scores = useRef<Score[]>([]);
  const thresholdRef = useRef(0.5);

  const refreshHistory = useCallback(() => {
    getJson<SessionSummary[]>("/api/sessions").then(setHistory).catch(() => undefined);
  }, []);

  useEffect(() => {
    getJson<ModelInfo>("/api/model").then(setModel).catch((e) => setError(`API not reachable: ${e.message}`));
    getJson<PatientRecordings[]>("/api/recordings")
      .then((r) => {
        setRecordings(r);
        if (r.length) {
          setPatient(r[0].patient);
          const withSz = r[0].recordings.find((x) => x.seizures.length) ?? r[0].recordings[0];
          setRecording(withSz.name);
          if (withSz.seizures.length) setStartS(Math.max(0, Math.floor(withSz.seizures[0][0] - 120)));
        }
      })
      .catch(() => undefined);
    refreshHistory();
  }, [refreshHistory]);

  // WebSocket with automatic reconnect
  useEffect(() => {
    let ws: WebSocket | null = null;
    let retry: number | undefined;
    let closed = false;
    const connect = () => {
      ws = new WebSocket(wsUrl());
      ws.onopen = () => setConnected(true);
      ws.onclose = () => {
        setConnected(false);
        if (!closed) retry = window.setTimeout(connect, 1500);
      };
      ws.onmessage = (ev) => handle(JSON.parse(ev.data) as ServerMessage);
    };
    connect();
    return () => {
      closed = true;
      window.clearTimeout(retry);
      ws?.close();
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  const handle = (msg: ServerMessage) => {
    switch (msg.type) {
      case "start": {
        const n = Math.round(msg.display_fs * EEG_SECONDS);
        eegBuf.current = { data: msg.channels.map(() => new Float32Array(n)), write: 0, fs: msg.display_fs, t: 0 };
        scores.current = [];
        thresholdRef.current = msg.threshold;
        setChannels(msg.channels);
        setThreshold(msg.threshold);
        setSeizures(msg.seizures);
        setLoopS(msg.loop_s);
        setSessionId(msg.session_id);
        setSourceName(msg.source);
        setEvents([]);
        setAlert(null);
        setReportUrl(null);
        setRunning(true);
        setT(0);
        break;
      }
      case "eeg": {
        const buf = eegBuf.current;
        if (!buf) return;
        const n = buf.data[0].length;
        const len = msg.data[0]?.length ?? 0;
        for (let c = 0; c < msg.data.length; c++) {
          const row = msg.data[c];
          for (let k = 0; k < len; k++) buf.data[c][(buf.write + k) % n] = row[k];
        }
        buf.write = (buf.write + len) % n;
        buf.t = msg.t;
        setT(msg.t);
        break;
      }
      case "score":
        scores.current.push({ t: msg.t, prob: msg.prob, smoothed: msg.smoothed, alarm: msg.alarm });
        if (scores.current.length > 20000) scores.current.splice(0, 5000);
        setProb(msg.prob);
        setSmoothed(msg.smoothed);
        if (msg.smoothed < thresholdRef.current) setAlert((a) => (a && msg.t - a.t > 10 ? null : a));
        break;
      case "alert":
        setAlert({ t: msg.t, prob: msg.prob, top: msg.top_channels });
        break;
      case "event": {
        const { type: _ignored, ...ev } = msg;
        void _ignored;
        setEvents((e) => [...e, ev]);
        break;
      }
      case "stop":
        setRunning(false);
        setReportUrl(apiUrl(msg.report));
        refreshHistory();
        break;
    }
  };

  const start = async () => {
    setError(null);
    try {
      await postJson("/api/session/start", {
        source,
        speed,
        ...(source === "file" ? { patient, recording, start_s: startS } : {}),
      });
    } catch (e) {
      setError((e as Error).message);
    }
  };

  const stop = async () => {
    await postJson("/api/session/stop", {}).catch((e) => setError((e as Error).message));
  };

  const recs = recordings.find((p) => p.patient === patient)?.recordings ?? [];
  const selectedRec = recs.find((r) => r.name === recording);
  const level = smoothed >= threshold ? "high" : smoothed >= threshold * 0.6 ? "medium" : "low";
  const openEvent = alert && running && smoothed >= threshold;

  return (
    <div className="app">
      <header>
        <div className="brand">
          <img src="/favicon.svg" alt="" />
          <div>
            <h1>NeuroGuard</h1>
            <span>Real-time EEG seizure detection</span>
          </div>
        </div>
        <div className="status">
          <span className={`dot ${connected ? "ok" : "bad"}`} /> {connected ? "API connected" : "API offline"}
          {model && (
            <span className="model">
              {model.model_name} · {model.file} · {model.channels.length} ch @ {model.fs} Hz
            </span>
          )}
        </div>
      </header>

      {model?.trained_on && <div className="note">Demo model: {model.trained_on}</div>}
      {error && <div className="error">{error}</div>}

      <section className="controls card">
        <label>
          Source
          <select value={source} onChange={(e) => setSource(e.target.value as Source)} disabled={running}>
            <option value="synthetic">Synthetic demo</option>
            <option value="file" disabled={!recordings.length}>
              Recorded EEG (CHB-MIT){!recordings.length ? " - none processed" : ""}
            </option>
            <option value="lsl">LSL stream</option>
          </select>
        </label>
        {source === "file" && (
          <>
            <label>
              Patient
              <select value={patient} onChange={(e) => setPatient(e.target.value)} disabled={running}>
                {recordings.map((p) => (
                  <option key={p.patient}>{p.patient}</option>
                ))}
              </select>
            </label>
            <label>
              Recording
              <select value={recording} onChange={(e) => setRecording(e.target.value)} disabled={running}>
                {recs.map((r) => (
                  <option key={r.name} value={r.name}>
                    {r.name} {r.seizures.length ? `(${r.seizures.length} seizure${r.seizures.length > 1 ? "s" : ""})` : ""}
                  </option>
                ))}
              </select>
            </label>
            <label>
              Start at (s)
              <input type="number" min={0} value={startS} onChange={(e) => setStartS(Number(e.target.value))} disabled={running} />
            </label>
            {selectedRec?.seizures.length ? (
              <span className="hint">Seizures at {selectedRec.seizures.map(([s, e]) => `${s}-${e}s`).join(", ")}</span>
            ) : null}
          </>
        )}
        {source !== "lsl" && (
          <label>
            Speed
            <select value={speed} onChange={(e) => setSpeed(Number(e.target.value))} disabled={running}>
              {[1, 2, 5, 10, 20].map((s) => (
                <option key={s} value={s}>
                  {s}x
                </option>
              ))}
            </select>
          </label>
        )}
        <div className="buttons">
          {!running ? (
            <button className="primary" onClick={start} disabled={!connected}>
              Start monitoring
            </button>
          ) : (
            <button className="danger" onClick={stop}>
              Stop and create report
            </button>
          )}
        </div>
      </section>

      {openEvent && (
        <div className="alert-banner" role="alert">
          <strong>Seizure-like activity detected</strong> at {fmt(alert!.t)} · probability {alert!.prob.toFixed(2)} · top
          channels {alert!.top.join(", ")}
        </div>
      )}

      <section className="tiles">
        <div className="tile">
          <span>Session</span>
          <b>{sessionId ? `#${sessionId}` : "-"}</b>
          <small>{sourceName || "not started"}</small>
        </div>
        <div className="tile">
          <span>Elapsed (stream time)</span>
          <b>{fmt(t)}</b>
          <small>{running ? "monitoring" : "idle"}</small>
        </div>
        <div className={`tile risk-${level}`}>
          <span>Seizure probability</span>
          <b>{smoothed.toFixed(2)}</b>
          <small>
            raw {prob.toFixed(2)} · threshold {threshold.toFixed(2)}
          </small>
        </div>
        <div className="tile">
          <span>Detected events</span>
          <b>{events.length + (openEvent ? 1 : 0)}</b>
          <small>{seizures.length ? `${seizures.length} annotated in recording` : "no annotations"}</small>
        </div>
      </section>

      <section className="card">
        <h2>Live EEG · last {EEG_SECONDS} s</h2>
        <EEGView buffer={eegBuf} channels={channels.length ? channels : model?.channels ?? []} highlight={alert?.top ?? []} alarm={!!openEvent} seconds={EEG_SECONDS} />
      </section>

      <section className="card">
        <h2>
          Seizure probability · last {RISK_SECONDS / 60} min
          <span className="legend">
            <i className="sw smooth" /> smoothed <i className="sw raw" /> raw <i className="sw thr" /> threshold <i className="sw gt" /> annotated seizure <i className="sw al" /> alarm
          </span>
        </h2>
        <RiskChart scores={scores} threshold={threshold} seizures={seizures} loopS={loopS} windowS={RISK_SECONDS} />
      </section>

      <div className="grid2">
        <section className="card">
          <h2>Event log</h2>
          {events.length === 0 ? (
            <p className="muted">No completed events yet.</p>
          ) : (
            <table>
              <thead>
                <tr>
                  <th>#</th>
                  <th>Alarm</th>
                  <th>Duration</th>
                  <th>Peak</th>
                  <th>Top channels</th>
                </tr>
              </thead>
              <tbody>
                {events.map((e, i) => (
                  <tr key={i}>
                    <td>{i + 1}</td>
                    <td>{fmt(e.alarm_t)}</td>
                    <td>{Math.round((e.end_t ?? e.alarm_t) - e.start_t)} s</td>
                    <td>{e.peak_prob.toFixed(2)}</td>
                    <td>{e.top_channels.join(", ")}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          )}
          {reportUrl && (
            <a className="report-link" href={reportUrl} target="_blank" rel="noreferrer">
              Open session report
            </a>
          )}
        </section>
        <section className="card">
          <h2>Past sessions</h2>
          {history.length === 0 ? (
            <p className="muted">None yet.</p>
          ) : (
            <table>
              <thead>
                <tr>
                  <th>#</th>
                  <th>Source</th>
                  <th>Length</th>
                  <th>Events</th>
                  <th />
                </tr>
              </thead>
              <tbody>
                {history.map((s) => (
                  <tr key={s.id}>
                    <td>{s.id}</td>
                    <td>{s.source}</td>
                    <td>{s.duration_s ? fmt(s.duration_s) : "running"}</td>
                    <td>{s.n_events}</td>
                    <td>
                      <a href={apiUrl(`/api/reports/${s.id}`)} target="_blank" rel="noreferrer">
                        Report
                      </a>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          )}
        </section>
      </div>

      <footer>
        Research prototype for education and portfolio use. Not a medical device, not clinically validated, and not
        for diagnosis or treatment.
      </footer>
    </div>
  );
}
