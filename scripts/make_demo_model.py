"""Build the small demo model shipped in models/demo/ (trained on SYNTHETIC EEG only).

It lets `docker compose up` show a working dashboard before you have downloaded CHB-MIT.
Never quote its numbers as results: real results come from `neuroguard-train` on CHB-MIT.

    python scripts/make_demo_model.py
"""

from __future__ import annotations

import json
import shutil
import tempfile
from pathlib import Path

from neuroguard.config import load_config
from neuroguard.data.synthetic import make_dataset
from neuroguard.export.onnx_export import export_checkpoint
from neuroguard.training.data import load_patient_windows
from neuroguard.training.lopo import run

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    cfg = load_config(overrides={"train.epochs": 12, "train.batch_size": 64, "train.max_folds": 1})
    with tempfile.TemporaryDirectory() as tmp:
        data, runs = Path(tmp) / "syn", Path(tmp) / "run"
        make_dataset(data, n_patients=5, n_recordings=2, minutes=15, seed=1)
        run(cfg, "cnn_lstm", data, runs, None, final=True)
        calib = load_patient_windows(data / "syn01", cfg).x[:256]
        out = ROOT / "models" / "demo"
        if out.exists():
            shutil.rmtree(out)
        info = export_checkpoint(runs / "final.pt", out, calib)
        info["trained_on"] = "synthetic EEG (neuroguard.data.synthetic) - demo only, not CHB-MIT"
        (out / "cnn_lstm.json").write_text(json.dumps(info, indent=2))
    print(f"Demo model written to {out}")


if __name__ == "__main__":
    main()
