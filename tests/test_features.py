import numpy as np

from neuroguard.features.extract import PER_CHANNEL, extract_features, feature_names


def test_feature_shape_and_finite():
    x = np.random.default_rng(0).standard_normal((5, 18, 512)).astype(np.float32)
    f = extract_features(x, 128)
    assert f.shape == (5, 18 * len(PER_CHANNEL))
    assert np.isfinite(f).all()
    assert len(feature_names([f"c{i}" for i in range(18)])) == f.shape[1]


def test_band_power_peaks_in_right_band():
    t = np.arange(512) / 128
    alpha = np.sin(2 * np.pi * 10 * t)[None, None, :]  # pure 10 Hz -> alpha band
    f = extract_features(alpha, 128).reshape(len(PER_CHANNEL))
    rel = {name: f[PER_CHANNEL.index(name)] for name in PER_CHANNEL if name.startswith("rel_")}
    assert max(rel, key=rel.get) == "rel_alpha"
    assert rel["rel_alpha"] > 0.9


def test_line_length_grows_with_frequency():
    t = np.arange(512) / 128
    slow = np.sin(2 * np.pi * 2 * t)[None, None, :]
    fast = np.sin(2 * np.pi * 20 * t)[None, None, :]
    ll = PER_CHANNEL.index("line_length")
    assert extract_features(fast, 128)[0, ll] > extract_features(slow, 128)[0, ll] * 5
