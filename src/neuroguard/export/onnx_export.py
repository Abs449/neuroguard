"""Export a trained PyTorch model to ONNX (FP32) and quantise it to INT8.

    neuroguard-export --checkpoint runs/eegnet_.../final.pt --calib-patient chb01

Writes models/<name>_fp32.onnx, models/<name>_int8.onnx and models/<name>.json (threshold, channels,
sampling rate, alarm settings) which the FastAPI service reads.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from neuroguard.config import add_config_arg, config_from_args


def export_fp32(model, n_channels: int, n_samples: int, path: Path, opset: int = 17) -> None:
    import torch

    model.eval()
    dummy = torch.randn(1, n_channels, n_samples)
    torch.onnx.export(
        model, (dummy,), str(path), input_names=["eeg"], output_names=["logit"],
        dynamic_axes={"eeg": {0: "batch"}, "logit": {0: "batch"}}, opset_version=opset, dynamo=False,
    )


def check_parity(model, path: Path, x: np.ndarray, atol: float = 1e-3) -> float:
    import onnxruntime as ort
    import torch

    with torch.no_grad():
        ref = model.eval()(torch.from_numpy(x)).numpy()
    sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    got = sess.run(None, {"eeg": x})[0]
    err = float(np.abs(ref - got).max())
    if err > atol:
        raise AssertionError(f"ONNX output differs from PyTorch by {err:.2e} (> {atol})")
    return err


class _Calib:
    """ONNX Runtime calibration reader over a small set of real windows."""

    def __init__(self, x: np.ndarray, batch: int = 32):
        self.batches = iter([{"eeg": x[i : i + batch]} for i in range(0, len(x), batch)])

    def get_next(self):
        return next(self.batches, None)

    def rewind(self):  # not needed for single-pass calibration
        pass


def quantize_int8(fp32: Path, int8: Path, calib: np.ndarray) -> None:
    from onnxruntime.quantization import CalibrationDataReader, QuantFormat, QuantType, quantize_static
    from onnxruntime.quantization.shape_inference import quant_pre_process

    pre = fp32.with_name(fp32.stem + "_pre.onnx")
    quant_pre_process(str(fp32), str(pre), skip_symbolic_shape=True)

    class Reader(_Calib, CalibrationDataReader):
        pass

    quantize_static(str(pre), str(int8), Reader(calib), quant_format=QuantFormat.QOperator, per_channel=True,
                    activation_type=QuantType.QUInt8, weight_type=QuantType.QInt8)
    pre.unlink(missing_ok=True)


def export_checkpoint(ckpt_path: Path, out_dir: Path, calib: np.ndarray, name: str | None = None) -> dict:
    import torch

    from neuroguard.models import build_model

    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model = build_model(ckpt["model_name"], ckpt["n_channels"], ckpt["n_samples"], int(ckpt["fs"]))
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    name = name or ckpt["model_name"]
    out_dir.mkdir(parents=True, exist_ok=True)
    fp32, int8 = out_dir / f"{name}_fp32.onnx", out_dir / f"{name}_int8.onnx"
    export_fp32(model, ckpt["n_channels"], ckpt["n_samples"], fp32)
    err = check_parity(model, fp32, calib[:16].astype(np.float32))
    quantize_int8(fp32, int8, calib.astype(np.float32))
    info = {k: ckpt[k] for k in ("model_name", "threshold", "fs", "channels", "window_s", "alarm",
                                  "n_channels", "n_samples")}
    info.update({"fp32": fp32.name, "int8": int8.name, "parity_max_abs_err": err,
                 "note": "Research prototype. Not a medical device."})
    (out_dir / f"{name}.json").write_text(json.dumps(info, indent=2))
    return info


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_config_arg(parser)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--calib-patient", required=True, help="Patient whose windows calibrate INT8 ranges")
    parser.add_argument("--data-dir", default=None)
    parser.add_argument("--out", default=None)
    parser.add_argument("--name", default=None)
    parser.add_argument("--calib-windows", type=int, default=512)
    args = parser.parse_args(argv)
    cfg = config_from_args(args)
    from neuroguard.training.data import load_patient_windows

    pw = load_patient_windows(Path(args.data_dir or cfg["paths"]["processed_dir"]) / args.calib_patient, cfg)
    rng = np.random.default_rng(0)
    calib = pw.x[rng.permutation(len(pw.x))[: args.calib_windows]].astype(np.float32)
    info = export_checkpoint(Path(args.checkpoint), Path(args.out or cfg["paths"]["models_dir"]), calib, args.name)
    print(json.dumps(info, indent=2))


if __name__ == "__main__":
    main()
