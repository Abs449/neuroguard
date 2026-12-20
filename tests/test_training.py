import json

import pytest

from neuroguard.training.lopo import run


def test_lopo_xgboost_end_to_end(synth_dir, cfg, tmp_path):
    pytest.importorskip("xgboost")
    cfg = {**cfg, "train": {**cfg["train"], "max_folds": 1}}
    df = run(cfg, "xgboost", synth_dir, tmp_path, None, final=False)
    assert len(df) == 1
    summary = json.loads((tmp_path / "summary.json").read_text())
    assert summary["protocol"] == "leave-one-patient-out"
    assert summary["auroc_mean"] > 0.8  # synthetic seizures are easy; this checks the plumbing works


def test_lopo_eegnet_smoke(synth_dir, cfg, tmp_path):
    pytest.importorskip("torch")
    cfg = {**cfg, "train": {**cfg["train"], "max_folds": 1, "epochs": 1, "batch_size": 64}}
    run(cfg, "eegnet", synth_dir, tmp_path, None, final=True)
    assert (tmp_path / "final.pt").exists()
