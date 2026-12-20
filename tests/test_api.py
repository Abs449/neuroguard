import time
from pathlib import Path

import numpy as np
from fastapi.testclient import TestClient

from neuroguard.serving.app import create_app
from neuroguard.serving.detector import OnnxModel, StreamingDetector

ROOT = Path(__file__).resolve().parents[1]
DEMO = ROOT / "models" / "demo" / "cnn_lstm.json"


def test_streaming_detector_scores_every_hop():
    model = OnnxModel(DEMO)
    det = StreamingDetector(model)
    x = np.random.default_rng(0).standard_normal((18, 128 * 10)).astype(np.float32)
    updates = [u for i in range(0, x.shape[1], 37) for u in det.push(x[:, i : i + 37])]
    assert [round(u.t) for u in updates] == [4, 5, 6, 7, 8, 9, 10]
    assert all(0 <= u.prob <= 1 for u in updates)


def test_api_predict_and_session(tmp_path):
    app = create_app(DEMO, data_dir=tmp_path / "none", db_path=tmp_path / "db.sqlite")
    with TestClient(app) as client:
        assert client.get("/api/health").json()["status"] == "ok"
        assert client.get("/api/model").json()["n_samples"] == 512
        bad = client.post("/api/predict", json={"eeg": [[0.0] * 10]})
        assert bad.status_code == 422
        window = np.random.default_rng(0).standard_normal((18, 512)).round(3).tolist()
        res = client.post("/api/predict", json={"eeg": window}).json()
        assert 0 <= res["probability"] <= 1 and len(res["top_channels"]) == 3

        with client.websocket_connect("/ws") as ws:
            sid = client.post("/api/session/start", json={"source": "synthetic", "speed": 50}).json()["session_id"]
            types = set()
            deadline = time.time() + 20
            while "score" not in types and time.time() < deadline:
                types.add(ws.receive_json()["type"])
            assert {"start", "eeg", "score"} <= types
        assert client.post("/api/session/stop").json()["stopped"] == sid
        report = client.get(f"/api/reports/{sid}")
        assert report.status_code == 200 and "Not for clinical use" in report.text
