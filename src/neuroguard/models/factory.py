from __future__ import annotations

from torch import nn

MODEL_NAMES = ("eegnet", "cnn_lstm", "transformer")


def build_model(name: str, n_channels: int = 18, n_samples: int = 512, fs: int = 128) -> nn.Module:
    if name == "eegnet":
        from neuroguard.models.eegnet import EEGNet
        return EEGNet(n_channels, n_samples, fs)
    if name == "cnn_lstm":
        from neuroguard.models.cnn_lstm import CNNLSTM
        return CNNLSTM(n_channels, n_samples, fs)
    if name == "transformer":
        from neuroguard.models.transformer import EEGTransformer
        return EEGTransformer(n_channels, n_samples, fs)
    raise ValueError(f"unknown model {name!r}; choose from {MODEL_NAMES} or 'xgboost'")
