import numpy as np
import pytest

torch = pytest.importorskip("torch")

from neuroguard.export.onnx_export import check_parity, export_fp32, quantize_int8  # noqa: E402
from neuroguard.models import MODEL_NAMES, build_model  # noqa: E402


@pytest.mark.parametrize("name", MODEL_NAMES)
def test_forward_shape(name):
    model = build_model(name).eval()
    out = model(torch.randn(4, 18, 512))
    assert out.shape == (4,)


@pytest.mark.parametrize("name", ["eegnet", "cnn_lstm", "transformer"])
def test_onnx_export_parity_and_int8(tmp_path, name):
    model = build_model(name).eval()
    fp32 = tmp_path / f"{name}.onnx"
    export_fp32(model, 18, 512, fp32)
    x = np.random.default_rng(0).standard_normal((8, 18, 512)).astype(np.float32)
    assert check_parity(model, fp32, x) < 1e-3
    int8 = tmp_path / f"{name}_int8.onnx"
    quantize_int8(fp32, int8, np.random.default_rng(1).standard_normal((64, 18, 512)).astype(np.float32))
    import onnxruntime as ort

    out = ort.InferenceSession(str(int8), providers=["CPUExecutionProvider"]).run(None, {"eeg": x})[0]
    assert out.shape == (8,)
