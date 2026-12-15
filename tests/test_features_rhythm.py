"""Rhythm features take R peaks as 500-Hz sample indices (what r_peaks returns)."""

import numpy as np

from ecg_guardian.features import r_peaks, rhythm_window_features, underlying_rhythm_cv
from synthetic_ecg import synthetic_ecg

FS = 500


def _peaks(beat_times_s) -> np.ndarray:
    return (np.asarray(beat_times_s) * FS).astype(int)


def test_underlying_rhythm_cv_sees_irregularity_after_the_first_two_seconds():
    # Regular for 2 s, then irregularly irregular (AF-like) for the rest of the 10-s record. No short
    # interval is followed by a compensating long one, so nothing is removed as an early-beat pair.
    regular = [0.2, 1.0, 1.8]
    irregular = np.cumsum([0.5, 0.6, 1.2, 1.1, 0.55, 0.7, 1.3, 0.65, 0.6]) + 1.8
    cv = underlying_rhythm_cv(_peaks(regular + list(irregular)), 0, 10)
    assert cv > 0.2


def test_underlying_rhythm_cv_is_near_zero_for_a_regular_rhythm():
    assert underlying_rhythm_cv(_peaks(np.arange(0.3, 10, 0.8)), 0, 10) < 0.02


def test_r_peaks_returns_500_hz_indices_that_give_the_true_rate():
    peaks = r_peaks(*synthetic_ecg(hr_bpm=75))
    assert peaks.max() > 1000                          # 500-Hz indices, not 100-Hz
    assert abs(rhythm_window_features(peaks, 0, 10)["hr_bpm"] - 75) <= 2
