"""Model zoo. ``build_model(name, n_channels, n_samples)`` returns a module that outputs one logit."""

from neuroguard.models.factory import MODEL_NAMES, build_model

__all__ = ["MODEL_NAMES", "build_model"]
