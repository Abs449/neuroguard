"""Explainability: SHAP for XGBoost, Integrated Gradients for the neural models.

    neuroguard-explain --run runs/xgboost_... --patient chb01
    neuroguard-explain --run runs/eegnet_...  --patient chb01

Writes PNG figures to <run>/explain/. The live service uses a model-agnostic channel-occlusion score
(see neuroguard.serving.detector) so every alert on the dashboard names the channels that drove it.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from neuroguard.config import add_config_arg, config_from_args
from neuroguard.data.store import load_meta
from neuroguard.features.extract import feature_names
from neuroguard.training.data import load_patient_windows


def shap_xgb(run: Path, x_windows: np.ndarray, channels: list[str], fs: float, out: Path) -> list[tuple[str, float]]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import shap
    from xgboost import XGBClassifier

    from neuroguard.features.extract import extract_features

    model = XGBClassifier()
    model.load_model(run / "final.json")
    feats = extract_features(x_windows, fs)
    names = feature_names(channels)
    explainer = shap.TreeExplainer(model)
    values = explainer.shap_values(feats)
    shap.summary_plot(values, feats, feature_names=names, show=False, max_display=20)
    plt.tight_layout()
    plt.savefig(out / "shap_summary.png", dpi=150)
    plt.close()
    imp = np.abs(values).mean(0)
    order = np.argsort(imp)[::-1][:20]
    return [(names[i], float(imp[i])) for i in order]


def integrated_gradients(run: Path, x_windows: np.ndarray, channels: list[str], fs: float,
                         out: Path) -> list[tuple[str, float]]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import torch
    from captum.attr import IntegratedGradients

    from neuroguard.models import build_model

    ckpt = torch.load(run / "final.pt", map_location="cpu", weights_only=False)
    model = build_model(ckpt["model_name"], ckpt["n_channels"], ckpt["n_samples"], int(ckpt["fs"])).eval()
    model.load_state_dict(ckpt["state_dict"])
    x = torch.from_numpy(x_windows.astype(np.float32))
    attr = IntegratedGradients(model).attribute(x, baselines=torch.zeros_like(x), n_steps=32,
                                                internal_batch_size=64).abs().numpy()
    mean_attr = attr.mean(0)  # (C, T)
    fig, ax = plt.subplots(2, 1, figsize=(10, 7), gridspec_kw={"height_ratios": [2, 1]})
    t = np.arange(x_windows.shape[-1]) / fs
    ax[0].imshow(mean_attr, aspect="auto", cmap="magma", extent=[0, t[-1], len(channels) - 0.5, -0.5])
    ax[0].set_yticks(range(len(channels)), channels, fontsize=7)
    ax[0].set_title("Integrated Gradients: mean |attribution| over seizure windows (channel x time)")
    ex = x_windows[0]
    for i, ch in enumerate(ex):
        ax[1].plot(t, ch.astype(float) / 6 - i, lw=0.5, color="k")
    ax[1].set_yticks([-i for i in range(len(channels))], channels, fontsize=6)
    ax[1].set_xlabel("time in window (s)")
    ax[1].set_title("Example seizure window")
    fig.tight_layout()
    fig.savefig(out / "integrated_gradients.png", dpi=150)
    plt.close(fig)
    ch_imp = mean_attr.mean(1)
    order = np.argsort(ch_imp)[::-1]
    return [(channels[i], float(ch_imp[i])) for i in order]


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_config_arg(parser)
    parser.add_argument("--run", required=True, help="Run directory that contains final.pt or final.json")
    parser.add_argument("--patient", required=True)
    parser.add_argument("--data-dir", default=None)
    parser.add_argument("--max-windows", type=int, default=256)
    args = parser.parse_args(argv)
    cfg = config_from_args(args)
    run = Path(args.run)
    pdir = Path(args.data_dir or cfg["paths"]["processed_dir"]) / args.patient
    meta = load_meta(pdir)
    pw = load_patient_windows(pdir, cfg)
    ictal = pw.x[pw.y == 1][: args.max_windows]
    if len(ictal) == 0:
        raise SystemExit(f"{args.patient} has no seizure windows to explain")
    out = run / "explain"
    out.mkdir(exist_ok=True)
    if (run / "final.json").exists():
        top = shap_xgb(run, ictal, meta.channels, meta.fs, out)
    else:
        top = integrated_gradients(run, ictal, meta.channels, meta.fs, out)
    (out / f"top_{args.patient}.json").write_text(json.dumps(top, indent=2))
    print("Most important inputs:")
    for name, val in top[:10]:
        print(f"  {name:28s} {val:.4f}")
    print(f"Figures written to {out}")


if __name__ == "__main__":
    main()
