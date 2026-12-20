import numpy as np

from neuroguard.evaluation.alarm import AlarmConfig, AlarmState, alarms_for_sequence
from neuroguard.evaluation.metrics import RecordingScores, event_metrics, tune_threshold, window_metrics


def _rec(probs, seizures, duration=None):
    probs = np.asarray(probs, dtype=float)
    times = np.arange(1, len(probs) + 1, dtype=float)
    labels = np.zeros(len(probs), dtype=int)
    for s, e in seizures:
        labels[(times > s) & (times <= e)] = 1
    return RecordingScores("r", times, probs, labels, seizures, duration or float(len(probs)))


def test_alarm_needs_consecutive_and_respects_refractory():
    cfg = AlarmConfig(threshold=0.5, smooth_windows=1, consecutive=3, refractory_s=10)
    probs = [0.9, 0.9, 0.1, 0.9, 0.9, 0.9, 0.9, 0.9, 0.9, 0.9]
    assert alarms_for_sequence(probs, np.arange(1, 11), cfg) == [6]
    state = AlarmState(cfg)
    fired = [t for t in range(1, 40) if state.update(0.9, t)[1]]
    assert fired == [3, 13, 23, 33]


def test_event_metrics_counts_detection_latency_and_false_alarms():
    probs = np.zeros(3600)
    probs[1005:1040] = 0.95  # true seizure 1000-1060, detected
    probs[2000:2010] = 0.95  # false alarm
    rec = _rec(probs, [(1000.0, 1060.0), (3000.0, 3030.0)])
    cfg = AlarmConfig(threshold=0.5, smooth_windows=1, consecutive=3, refractory_s=60)
    m = event_metrics([rec], cfg, tolerance_s=30)
    assert m.n_seizures == 2 and m.n_detected == 1
    assert m.sensitivity == 0.5
    assert m.false_alarms == 1
    assert m.latencies_s == [8.0]  # probs[1005] is the window ending at t=1006; 3rd consecutive at t=1008
    assert abs(m.hours_interictal - (3600 - 90) / 3600) < 1e-9


def test_window_metrics_perfect_classifier():
    rec = _rec(np.r_[np.zeros(50), np.ones(10), np.zeros(40)], [(50.0, 60.0)])
    wm = window_metrics([rec])
    assert wm["auroc"] == 1.0 and wm["f1"] == 1.0


def test_tune_threshold_prefers_low_false_alarms():
    probs = np.full(7200, 0.3)
    probs[1000:1060] = 0.9
    probs[4000:4010] = 0.6  # would be a false alarm at thresholds <= 0.6
    rec = _rec(probs, [(995.0, 1060.0)])
    base = AlarmConfig(smooth_windows=1, consecutive=3, refractory_s=60)
    thr = tune_threshold([rec], base, target_fa_per_h=0.1)
    assert 0.6 < thr < 0.9
