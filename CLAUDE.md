# CLAUDE.md: NeuroGuard handoff notes

Context for Claude Code (or any collaborator) picking up this repo. Written 2026-12-20 when the first
version was built and pushed.

## Goal

Portfolio project for Aravind's application to the **Anugraha Exceed (AEPL) AI/ML Intern** role in Bengaluru
(the role mentions EEG and wearable biosignals, cognitive load, ONNX/edge inference and LSL). It should also
read well for general AI/ML roles and pass ATS keyword screening. It is pure software on public data.

**Not a medical device.** Keep the "not for clinical use" disclaimer in the README, the dashboard footer and the reports.

## Decisions already made

- Dataset: **CHB-MIT first** (PhysioNet, open access). **TUH EEG Seizure Corpus (TUSZ) is a later stretch goal**:
  train on TUSZ, test on CHB-MIT for cross-hospital generalisation. TUSZ needs a registration form emailed to NEDC.
- Evaluation protocol: **leave-one-patient-out** (honest, cross-patient). Report sensitivity, false alarms/hour,
  detection latency, F1, AUROC. Do not swap in random window splits as the headline result.
- Models: XGBoost baseline, EEGNet, CNN-LSTM, optional Transformer. The deployed model is the **CNN-LSTM INT8**,
  because EEGNet is too small (~1.6k params) to gain anything from INT8.
- Dashboard: **React + TypeScript (Vite)**. API: FastAPI + WebSocket. Streaming: LSL via pylsl.
- Machine: **Windows (native, not WSL2)**, **RTX 4060 8 GB**, PowerShell, VS Code. `train.num_workers: 0` is
  intentional for Windows.
- Repo lives at github.com/Abs449/neuroguard. Created private; Aravind should switch it to public.

## What is built (all CI green)

- `src/neuroguard/data/`: CHB-MIT download, summary parsing, MNE filtering (0.5-40 Hz, 60 Hz notch), resample to
  128 Hz, robust z-score, float16 `.npy` per recording + `meta.json`, window indexing, synthetic EEG generator.
- `features/`: 16 features x 18 channels. `models/`: eegnet, cnn_lstm, transformer.
- `training/lopo.py`: `neuroguard-train` CLI; LOPO with a validation patient per fold for early stopping and
  alarm-threshold tuning; `--final` trains the deployable model.
- `evaluation/`: `AlarmState` (shared by offline metrics and the live service), event and window metrics, threshold tuning.
- `explain.py` (SHAP / Integrated Gradients), `export/` (ONNX, static INT8 QOperator, benchmark).
- `serving/` (FastAPI app, streaming detector with occlusion channel importance, SQLite event log),
  `streaming/replay.py` (LSL publisher), `report/` (HTML session report).
- `dashboard/` React app, `tests/` (22 pytest tests, CPU + synthetic data), Docker Compose, `.github/workflows/ci.yml`.

## Still placeholder (do not present as real results)

- `models/demo/` holds a CNN-LSTM trained on **synthetic EEG only**, so the demo runs without the dataset.
  Its numbers mean nothing clinically.
- The README **Results** table is empty. Fill it from `runs/<model>_*/summary.json` after real CHB-MIT training.
- The README edge benchmark currently quotes the synthetic demo model; re-run on the real model.
- The resume bullets below have `[X]` placeholders. Only fill them with numbers the repo reproduces.

## Next steps

1. Set up per README "Full pipeline on Windows": Python 3.11 venv, CUDA PyTorch, `pip install -e ".[train,dev,lsl]"`,
   confirm `torch.cuda.is_available()`, run `pytest -q`.
2. `neuroguard-download --patients chb01 chb02 chb03 chb04 chb05` then `neuroguard-preprocess`.
3. Quick check: `neuroguard-train --model eegnet --set train.max_folds=2 train.epochs=3`.
4. Download all 24 cases, then full runs: `xgboost`, `eegnet`, `cnn_lstm`, each with `--final` (overnight).
5. `neuroguard-explain`, `neuroguard-export --checkpoint runs\cnn_lstm_<time>\final.pt --calib-patient chb01`,
   `neuroguard-benchmark --model models\cnn_lstm.json --patients chb01 chb02`.
6. Run the live demo on real EEG (`neuroguard-serve --model models\cnn_lstm.json`, `npm run dev` in `dashboard/`),
   take a new screenshot or GIF for `docs/img/`, and commit an exported real model if it is small.
7. Fill the README results table and the resume bullets. Make the repo public. Pin it on the GitHub profile.
8. Stretch: TUSZ cross-hospital experiment (needs a montage mapping from referential to the 18 bipolar pairs).

Likely rough edges on real data: some CHB-MIT files lack the 18 standard channels and are skipped (logged);
chb12 and a few others change montage mid-case. The full download is 42.6 GB and processed data is about 16 GB.

## Draft resume bullets (fill the brackets from real results)

**NeuroGuard: Real-Time EEG Seizure Detection** | Python, PyTorch, MNE, XGBoost, ONNX Runtime, FastAPI, LSL, React, Docker

- Built an end-to-end EEG seizure detection pipeline on the CHB-MIT dataset (24 patients, 198 seizures) using
  MNE-Python for band-pass and notch filtering, 4 s windowing, and band-power, line-length and entropy features.
- Trained and compared XGBoost, EEGNet and CNN-LSTM models with leave-one-patient-out cross-validation, reaching
  [X]% event sensitivity at [Y] false alarms per hour with [Z] s median detection latency.
- Deployed the model to edge with ONNX export and INT8 quantization, cutting model size by [A]x and CPU inference
  to [B] ms per window with under [C]% loss in sensitivity.
- Developed a real-time FastAPI inference service and React dashboard streaming EEG over Lab Streaming Layer (LSL),
  with live alerts, SHAP and Integrated Gradients explanations, and auto-generated clinical-style reports.
- Containerised the system with Docker and set up GitHub Actions CI with pytest unit and integration tests,
  ONNX parity checks and reproducible training configs.

For AEPL specifically, mention in the summary or cover note that the same pipeline (filtering, windowing,
EEGNet, ONNX INT8, LSL) carries over directly to cognitive-load estimation from EEG and wearable signals.

## Working conventions

- Run `ruff check src tests scripts` and `pytest -q` before pushing; CI runs both.
- All settings live in `configs/default.yaml`; override from the CLI with `--set section.key=value`.
- Keep offline evaluation and the live service on the same `AlarmState` logic.
- Never commit `data/` or `runs/` (ignored at the repo root).
