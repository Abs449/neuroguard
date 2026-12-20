"""XGBoost baseline on handcrafted features."""

from __future__ import annotations

import numpy as np

from neuroguard.features.extract import extract_features
from neuroguard.training.data import PatientWindows


def features_for(pw: PatientWindows, fs: float, batch: int = 4096) -> np.ndarray:
    return np.concatenate([extract_features(pw.x[i : i + batch], fs) for i in range(0, len(pw.x), batch)])


def train_xgb(train_x: np.ndarray, train_y: np.ndarray, seed: int = 42, device: str = "cpu"):
    from xgboost import XGBClassifier

    pos = max(train_y.sum(), 1)
    model = XGBClassifier(
        n_estimators=400, max_depth=6, learning_rate=0.05, subsample=0.8, colsample_bytree=0.5,
        tree_method="hist", device=device, eval_metric="aucpr", random_state=seed,
        scale_pos_weight=float((len(train_y) - pos) / pos),
    )
    model.fit(train_x, train_y)
    return model


def xgb_predict_fn(model, fs: float):
    def predict(xb: np.ndarray) -> np.ndarray:
        return model.predict_proba(extract_features(xb, fs))[:, 1]
    return predict
