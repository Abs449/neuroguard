"""Leave-one-patient-out training and evaluation.

    neuroguard-train --model xgboost
    neuroguard-train --model eegnet --final          # also trains a deployable model on all patients
    neuroguard-train --model cnn_lstm --set train.max_folds=3 train.epochs=5   # quick run

For every test patient: one other patient is held out for early stopping and alarm-threshold tuning,
the rest are used for training. The test patient is never seen during training or tuning.
Outputs (under runs/<model>_<time>/): per_patient.csv, summary.json, scores/<patient>.npz, final.pt
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from neuroguard.config import add_config_arg, config_from_args
from neuroguard.data.store import list_patients, load_meta
from neuroguard.evaluation.alarm import AlarmConfig
from neuroguard.evaluation.metrics import event_metrics, tune_threshold, window_metrics
from neuroguard.training.data import load_patient_windows, score_patient


def _fit_and_predictor(model_name: str, train, val, cfg, fs):
    """Train one model; return (predict_fn, artefact_to_save)."""
    if model_name == "xgboost":
        from neuroguard.training.xgb import features_for, train_xgb, xgb_predict_fn

        x = np.concatenate([features_for(p, fs) for p in train])
        y = np.concatenate([p.y for p in train])
        try:
            import torch
            device = "cuda" if torch.cuda.is_available() else "cpu"
        except ImportError:
            device = "cpu"
        model = train_xgb(x, y, cfg["train"]["seed"], device)
        return xgb_predict_fn(model, fs), model
    from neuroguard.training.deep import get_device, torch_predict_fn, train_deep

    model = train_deep(model_name, train, val, cfg, int(fs))
    return torch_predict_fn(model, get_device()), model


def _save_model(model_name: str, model, path: Path, cfg: dict, meta, threshold: float) -> None:
    info = {
        "model_name": model_name, "threshold": threshold, "fs": meta.fs, "channels": meta.channels,
        "window_s": cfg["windows"]["length_s"], "alarm": {**cfg["alarm"], "threshold": threshold},
    }
    if model_name == "xgboost":
        model.save_model(path.with_suffix(".json"))
        path.with_suffix(".meta.json").write_text(json.dumps(info, indent=2))
    else:
        import torch
        torch.save({**info, "state_dict": model.state_dict(),
                    "n_channels": len(meta.channels), "n_samples": int(meta.fs * cfg["windows"]["length_s"])},
                   path.with_suffix(".pt"))


def run(cfg: dict, model_name: str, data_dir: Path, out_dir: Path, patients: list[str] | None,
        final: bool) -> pd.DataFrame:
    patients = patients or list_patients(data_dir)
    if len(patients) < 3:
        raise SystemExit("Need at least 3 patients for leave-one-patient-out (train / validation / test).")
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "scores").mkdir(exist_ok=True)
    (out_dir / "config.json").write_text(json.dumps({"model": model_name, **cfg}, indent=2))
    fs = load_meta(data_dir / patients[0]).fs
    print(f"Loading training windows for {len(patients)} patients ...")
    windows = {p: load_patient_windows(data_dir / p, cfg, seed=cfg["train"]["seed"]) for p in patients}
    for p, w in windows.items():
        print(f"  {p}: {int(w.y.sum())} ictal / {int((1 - w.y).sum())} interictal windows")
    base_alarm = AlarmConfig.from_cfg(cfg)
    tol = cfg["alarm"]["detect_tolerance_s"]
    rows = []
    folds = patients[: cfg["train"]["max_folds"]] if cfg["train"].get("max_folds") else patients
    for k, test in enumerate(folds):
        t0 = time.time()
        others = [p for p in patients if p != test]
        # Validation patient: the next one with seizures, so threshold tuning has something to find.
        val = next((p for p in others[k % len(others):] + others if windows[p].y.sum() > 0), others[0])
        train = [windows[p] for p in others if p != val]
        print(f"\n[fold {k + 1}/{len(folds)}] test={test} val={val} train={len(train)} patients")
        predict, model = _fit_and_predictor(model_name, train, [windows[val]], cfg, fs)
        val_scores = score_patient(predict, data_dir / val, cfg)
        thr = tune_threshold(val_scores, base_alarm, cfg["alarm"]["target_fa_per_h"], tol)
        alarm = AlarmConfig(thr, base_alarm.smooth_windows, base_alarm.consecutive, base_alarm.refractory_s)
        test_scores = score_patient(predict, data_dir / test, cfg)
        ev = event_metrics(test_scores, alarm, tol)
        wm = window_metrics(test_scores, thr)
        row = {"patient": test, "threshold": thr, **{k2: v for k2, v in ev.as_dict().items() if k2 != "latencies_s"},
               **wm, "fold_minutes": round((time.time() - t0) / 60, 1)}
        rows.append(row)
        np.savez_compressed(out_dir / "scores" / f"{test}.npz",
                            **{f"{r.name}__probs": r.probs.astype(np.float16) for r in test_scores},
                            **{f"{r.name}__times": r.times.astype(np.float32) for r in test_scores},
                            latencies=np.array(ev.latencies_s))
        print(f"  sensitivity {ev.sensitivity:.2f} ({ev.n_detected}/{ev.n_seizures}) | FA/h {ev.fa_per_hour:.2f} | "
              f"latency {ev.median_latency_s:.1f}s | F1 {wm['f1']:.3f} AUROC {wm['auroc']:.3f} | thr {thr:.2f}")
        pd.DataFrame(rows).to_csv(out_dir / "per_patient.csv", index=False)

    df = pd.DataFrame(rows)
    tot_sz, tot_det = df["n_seizures"].sum(), df["n_detected"].sum()
    summary = {
        "model": model_name,
        "protocol": "leave-one-patient-out",
        "n_patients": len(df),
        "seizures": int(tot_sz),
        "detected": int(tot_det),
        "sensitivity_pooled": float(tot_det / tot_sz) if tot_sz else None,
        "fa_per_hour_pooled": float(df["false_alarms"].sum() / df["hours_interictal"].sum()),
        **{f"{m}_mean": float(df[m].mean()) for m in ("sensitivity", "fa_per_hour", "median_latency_s", "f1", "auroc", "auprc")},
        **{f"{m}_std": float(df[m].std()) for m in ("sensitivity", "fa_per_hour", "f1", "auroc")},
    }
    summary = {k: (None if isinstance(v, float) and np.isnan(v) else v) for k, v in summary.items()}
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    print("\nSUMMARY\n" + json.dumps(summary, indent=2))

    if final:
        # Deployable model: train on every patient except one validation patient used for the threshold.
        val = next(p for p in patients if windows[p].y.sum() > 0)
        print(f"\nTraining final model on {len(patients) - 1} patients (val={val}) ...")
        train = [windows[p] for p in patients if p != val]
        predict, model = _fit_and_predictor(model_name, train, [windows[val]], cfg, fs)
        thr = tune_threshold(score_patient(predict, data_dir / val, cfg), base_alarm,
                             cfg["alarm"]["target_fa_per_h"], tol)
        _save_model(model_name, model, out_dir / "final", cfg, load_meta(data_dir / val), thr)
        print(f"Saved final model to {out_dir / 'final'}.* (threshold {thr:.2f})")
    return df


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_config_arg(parser)
    parser.add_argument("--model", default="eegnet", choices=["xgboost", "eegnet", "cnn_lstm", "transformer"])
    parser.add_argument("--data-dir", default=None, help="Processed data dir (default: paths.processed_dir)")
    parser.add_argument("--patients", nargs="*", default=None)
    parser.add_argument("--out", default=None)
    parser.add_argument("--final", action="store_true", help="Also train and save a deployable model")
    args = parser.parse_args(argv)
    cfg = config_from_args(args)
    data_dir = Path(args.data_dir or cfg["paths"]["processed_dir"])
    out = Path(args.out or Path(cfg["paths"]["runs_dir"]) / f"{args.model}_{time.strftime('%Y%m%d_%H%M%S')}")
    run(cfg, args.model, data_dir, out, args.patients, args.final)


if __name__ == "__main__":
    main()
