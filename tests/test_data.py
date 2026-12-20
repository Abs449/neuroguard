import numpy as np

from neuroguard.data.channels import match_channels, normalize
from neuroguard.data.store import list_patients, load_meta
from neuroguard.data.summary import parse_summary_text
from neuroguard.data.windows import ictal_fraction, near_seizure, stream_windows, training_windows

SUMMARY = """
File Name: chb01_03.edf
File Start Time: 13:43:04
Number of Seizures in File: 1
Seizure Start Time: 2996 seconds
Seizure End Time: 3036 seconds

File Name: chb01_04.edf
Number of Seizures in File: 0

File Name: chb06_01.edf
Number of Seizures in File: 2
Seizure 1 Start Time: 1724 seconds
Seizure 1 End Time: 1738 seconds
Seizure 2 Start Time: 7461 seconds
Seizure 2 End Time: 7476 seconds
"""


def test_parse_summary_handles_both_formats():
    sz = parse_summary_text(SUMMARY)
    assert sz["chb01_03.edf"] == [(2996.0, 3036.0)]
    assert sz["chb01_04.edf"] == []
    assert sz["chb06_01.edf"] == [(1724.0, 1738.0), (7461.0, 7476.0)]


def test_channel_matching_strips_duplicate_suffix():
    assert normalize("T8-P8-0") == "T8-P8"
    raw = ["FP1-F7", "T8-P8-0", "T8-P8-1", "CZ-PZ"]
    assert match_channels(raw, ["fp1-f7", "T8-P8", "CZ-PZ"]) == ["FP1-F7", "T8-P8-0", "CZ-PZ"]
    assert match_channels(raw, ["FZ-CZ"]) is None


def test_ictal_fraction_and_exclusion():
    starts = np.array([0.0, 8.0, 10.0, 18.0, 30.0])
    frac = ictal_fraction(starts, 4.0, [(10.0, 20.0)])
    np.testing.assert_allclose(frac, [0, 0.5, 1, 0.5, 0])
    near = near_seizure(starts, 4.0, [(10.0, 20.0)], postictal_s=15)
    assert near.tolist() == [False, True, True, True, True]


def test_stream_windows_count():
    starts = stream_windows(n_samples=128 * 60, fs=128, length_s=4, hop_s=1)
    assert len(starts) == 57 and starts[1] == 128


def test_training_windows_are_balanced(synth_dir, cfg):
    patient = list_patients(synth_dir)[0]
    meta = load_meta(synth_dir / patient)
    idx = training_windows(meta, cfg, np.random.default_rng(0))
    n_pos, n_neg = int(idx.label.sum()), int((1 - idx.label).sum())
    assert n_pos > 10
    assert n_neg <= cfg["windows"]["interictal_ratio"] * n_pos
    # every ictal window overlaps a seizure by at least the configured fraction
    for r, s in zip(idx.rec[idx.label == 1], idx.start[idx.label == 1], strict=True):
        f = ictal_fraction(np.array([s / meta.fs]), cfg["windows"]["length_s"], meta.recordings[r].seizures)
        assert f[0] >= cfg["windows"]["ictal_overlap"]
