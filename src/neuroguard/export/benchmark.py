"""Compare FP32 and INT8 ONNX models: file size, CPU latency per window, and detection quality.

    neuroguard-benchmark --model models/eegnet.json --patients chb01 chb02
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort

from neuroguard.config import add_config_arg, config_from_args


def make_session(path: Path, threads: int = 1) -> ort.InferenceSession:
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = threads
    opts.inter_op_num_threads = 1
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    return ort.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"])


def latency_ms(sess: ort.InferenceSession, shape: tuple[int, int], runs: int = 300) -> dict:
    x = np.random.default_rng(0).standard_normal((1, *shape)).astype(np.float32)
    for _ in range(20):
        sess.run(None, {"eeg": x})
    times = []
    for _ in range(runs):
        t0 = time.perf_counter()
        sess.run(None, {"eeg": x})
        times.append((time.perf_counter() - t0) * 1000)
    return {"median_ms": float(np.median(times)), "p95_ms": float(np.percentile(times, 95))}


def onnx_predict_fn(sess: ort.InferenceSession):
    def predict(xb: np.ndarray) -> np.ndarray:
        logits = sess.run(None, {"eeg": xb.astype(np.float32)})[0]
        return 1 / (1 + np.exp(-logits))
    return predict


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_config_arg(parser)
    parser.add_argument("--model", required=True, help="models/<name>.json written by neuroguard-export")
    parser.add_argument("--patients", nargs="*", default=[], help="Patients to measure detection quality on")
    parser.add_argument("--data-dir", default=None)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--out", default=None, help="Write results JSON here")
    args = parser.parse_args(argv)
    cfg = config_from_args(args)
    info_path = Path(args.model)
    info = json.loads(info_path.read_text())
    shape = (info["n_channels"], info["n_samples"])
    results = {}
    for kind in ("fp32", "int8"):
        path = info_path.parent / info[kind]
        sess = make_session(path, args.threads)
        res = {"size_kb": round(path.stat().st_size / 1024, 1), **latency_ms(sess, shape)}
        if args.patients:
            from neuroguard.evaluation.alarm import AlarmConfig
            from neuroguard.evaluation.metrics import event_metrics, window_metrics
            from neuroguard.training.data import score_patient

            data_dir = Path(args.data_dir or cfg["paths"]["processed_dir"])
            scores = [s for p in args.patients for s in score_patient(onnx_predict_fn(sess), data_dir / p, cfg)]
            a = info["alarm"]
            ev = event_metrics(scores, AlarmConfig(info["threshold"], a["smooth_windows"], a["consecutive"],
                                                   a["refractory_s"]), a["detect_tolerance_s"])
            res.update({"sensitivity": ev.sensitivity, "fa_per_hour": ev.fa_per_hour,
                        "auroc": window_metrics(scores, info["threshold"])["auroc"]})
        results[kind] = res
    results["size_reduction_x"] = round(results["fp32"]["size_kb"] / results["int8"]["size_kb"], 2)
    results["speedup_x"] = round(results["fp32"]["median_ms"] / results["int8"]["median_ms"], 2)
    print(f"{'':6s} {'size KB':>9s} {'median ms':>10s} {'p95 ms':>8s} {'sens':>6s} {'FA/h':>6s}")
    for kind in ("fp32", "int8"):
        r = results[kind]
        print(f"{kind:6s} {r['size_kb']:9.1f} {r['median_ms']:10.3f} {r['p95_ms']:8.3f} "
              f"{r.get('sensitivity', float('nan')):6.2f} {r.get('fa_per_hour', float('nan')):6.2f}")
    print(f"INT8 is {results['size_reduction_x']}x smaller and {results['speedup_x']}x faster (median, "
          f"{args.threads} thread)")
    if args.out:
        Path(args.out).write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
