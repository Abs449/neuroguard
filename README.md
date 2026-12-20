# NeuroGuard: Real-Time EEG Seizure Detection

End-to-end epileptic seizure detection from scalp EEG: from raw CHB-MIT EDF files to a quantised edge model,
a real-time streaming API and a clinician-style dashboard.

![NeuroGuard dashboard raising a live seizure alert](docs/img/dashboard.jpg)

> **Not for clinical use.** NeuroGuard is a research and portfolio project. It is not a medical device, has not
> been clinically validated or reviewed by any regulator, and must not be used for diagnosis or treatment.

**Stack:** Python · PyTorch · MNE-Python · XGBoost · scikit-learn · SHAP · Captum · ONNX / ONNX Runtime (INT8) ·
FastAPI · WebSocket · Lab Streaming Layer (LSL) · React + TypeScript · SQLite · Docker · GitHub Actions

## What it does

| Stage | Implementation |
| --- | --- |
| Data | [CHB-MIT Scalp EEG](https://physionet.org/content/chbmit/) (24 cases, 198 seizures, open access) |
| Preprocessing | 18 common bipolar channels, 0.5-40 Hz band-pass, 60 Hz notch, resample to 128 Hz, robust z-score (MNE) |
| Windows | 4 s windows; dense seizure sampling + capped interictal sampling; 30 min post-ictal exclusion |
| Features | Band powers, relative band powers, line length, variance, Hjorth, zero crossings, spectral + permutation entropy (288 per window) |
| Models | XGBoost baseline, EEGNet, CNN-LSTM, patch Transformer (optional) |
| Training | Mixed precision, focal loss, class-balanced sampling, early stopping; fits an 8 GB GPU |
| Evaluation | **Leave-one-patient-out**; event sensitivity, false alarms per hour, detection latency, F1, AUROC, AUPRC |
| Alarm logic | Moving-average smoothing, N-consecutive rule, refractory period; threshold tuned on a held-out validation patient |
| Explainability | SHAP (XGBoost), Integrated Gradients (neural nets), live channel-occlusion scores per alert |
| Edge | ONNX export with parity test, static INT8 quantisation, single-thread CPU latency benchmark |
| Real time | LSL replay publisher, FastAPI streaming detector, WebSocket to a React dashboard |
| Reporting | SQLite event log and a printable doctor-style session report |
| Engineering | pytest suite, ruff, GitHub Actions CI, Docker Compose |

## Architecture

```text
 CHB-MIT EDF  ->  LSL replay  ->  FastAPI service ------------------->  React dashboard
 (or a headset)   (pylsl)         ring buffer, ONNX Runtime INT8        live EEG, probability,
                                  smoothing + alarm, occlusion          alerts, event log
                                          |
                                          v
                                  SQLite event log  ->  session report (HTML / PDF)
```

The same `AlarmState` class is used in offline evaluation and in the live service, so the metrics describe
exactly what the dashboard does.

## Results

Fill these in from `runs/<model>_*/summary.json` after training on CHB-MIT (see below).
Leave-one-patient-out means the test patient is never seen during training or threshold tuning.

| Model | Sensitivity | FA/h | Median latency (s) | F1 | AUROC |
| --- | --- | --- | --- | --- | --- |
| XGBoost (features) | | | | | |
| EEGNet | | | | | |
| CNN-LSTM | | | | | |

Edge benchmark (`neuroguard-benchmark`, 1 CPU thread, per 4 s window). The numbers below come from the
**demo model trained on synthetic EEG**, measured in CI; re-run on your CHB-MIT model:

| CNN-LSTM | Size | Median latency | p95 latency |
| --- | --- | --- | --- |
| FP32 | 289 KB | 0.24 ms | 0.29 ms |
| INT8 | 180 KB | 0.08 ms | 0.10 ms |

EEGNet has only ~1.6k parameters, so INT8 quantisation does not make it smaller or faster; the CNN-LSTM gains
about 1.6x in size and 3x in latency. That trade-off is reported rather than hidden.

## Quick start: demo in two minutes (no dataset needed)

The repo ships a tiny model trained on **synthetic** EEG (`models/demo/`), so the dashboard works out of the box.
Its outputs mean nothing clinically; it exists to show the system running.

```powershell
docker compose up --build
# dashboard: http://localhost:8080    API docs: http://localhost:8000/docs
```

Choose **Synthetic demo**, set speed to 20x, and press **Start monitoring**. Stop to get the session report.

## Full pipeline on Windows (RTX 4060)

Tested with Python 3.11 in PowerShell. Use VS Code's terminal or plain PowerShell.

### 1. Set up

```powershell
git clone https://github.com/<your-username>/neuroguard.git
cd neuroguard
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1          # if blocked: Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
python -m pip install --upgrade pip

# PyTorch with CUDA. Check https://pytorch.org/get-started/locally/ for the current command.
pip install torch --index-url https://download.pytorch.org/whl/cu126
pip install -e ".[train,dev,lsl]"

python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
pytest -q
```

### 2. Download and preprocess CHB-MIT

Raw data is 42.6 GB; processed float16 signals take roughly 16 GB. Start with a few patients, then scale up.

```powershell
neuroguard-download --patients chb01 chb02 chb03 chb04 chb05   # or no flag for all 24 cases
neuroguard-preprocess
```

### 3. Train with leave-one-patient-out

```powershell
neuroguard-train --model xgboost --final
neuroguard-train --model eegnet --final
neuroguard-train --model cnn_lstm --final
# quick check first:  neuroguard-train --model eegnet --set train.max_folds=2 train.epochs=3
```

Each run writes `runs/<model>_<time>/per_patient.csv`, `summary.json`, per-patient score traces and `final.*`.
A full 24-fold EEGNet run is a few hours on an RTX 4060; leave it overnight.

### 4. Explain, export, benchmark

```powershell
neuroguard-explain --run runs\cnn_lstm_<time> --patient chb01
neuroguard-export --checkpoint runs\cnn_lstm_<time>\final.pt --calib-patient chb01
neuroguard-benchmark --model models\cnn_lstm.json --patients chb01 chb02 --out runs\benchmark.json
```

### 5. Run the live system on real EEG

```powershell
# terminal 1: API with your CHB-MIT model
neuroguard-serve --model models\cnn_lstm.json

# terminal 2: dashboard (Node.js 20+)
cd dashboard; npm install; npm run dev        # http://localhost:5173

# optional terminal 3: stream a recording over LSL, like a headset would
neuroguard-replay --patient chb01 --recording chb01_03 --start 2900
```

In the dashboard choose **Recorded EEG** (replays a processed file) or **LSL stream**.

## Repository layout

```text
configs/default.yaml        every setting: channels, filters, windows, alarm, training
src/neuroguard/
  data/                     download, EDF loading, filtering, windowing, labels, synthetic EEG
  features/                 handcrafted EEG features
  models/                   eegnet, cnn_lstm, transformer
  training/                 LOPO driver, deep and XGBoost training
  evaluation/               alarm logic, event and window metrics, threshold tuning
  explain.py                SHAP and Integrated Gradients
  export/                   ONNX export, INT8 quantisation, benchmark
  serving/                  FastAPI app, streaming detector, sources, SQLite log
  streaming/                LSL replay publisher
  report/                   session report template
dashboard/                  React + TypeScript (Vite)
tests/                      pytest suite (runs on CPU with synthetic data)
docker/, docker-compose.yml containers for API and dashboard
.github/workflows/ci.yml    lint, tests, benchmark, dashboard build, Docker smoke test
```

## Where this could be used

| Setting | Problem today | Role of a detector like this |
| --- | --- | --- |
| Hospital EEG review | Neurologists review 24-72 h of long-term EEG by hand | Flag candidate segments so review jumps to them |
| Ward or ICU | Non-convulsive seizures go unnoticed between reviews | Live alerts within seconds |
| Home headband | Seizure diaries are unreliable | Small INT8 model on a phone or low-power board |

## Limitations

- CHB-MIT is paediatric data from one hospital with one montage; results will not transfer automatically.
- Leave-one-patient-out scores are much lower than the patient-specific scores many papers report. That is
  expected; it is the honest setting for a system that must work on new patients.
- Pre-filtered, z-scored replay is used for streaming; a real device would need the same filters run online.
- Next step: train on the TUH EEG Seizure Corpus and test on CHB-MIT to measure cross-hospital generalisation.

## Data licence and citation

CHB-MIT is distributed by PhysioNet under the Open Data Commons Attribution License v1.0. Please cite:
Shoeb, A. *Application of Machine Learning to Epileptic Seizure Onset Detection and Treatment*. PhD thesis, MIT, 2009;
and Goldberger, A. et al. *PhysioBank, PhysioToolkit, and PhysioNet*. Circulation 101(23), 2000.

## Licence

MIT for the code in this repository.
