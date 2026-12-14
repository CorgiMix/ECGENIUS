"""Synthetic 12-lead ECGs with known intervals, so API tests need no PTB-XL data."""

import numpy as np

FS = 500
QUALITY_THR = {"baseline_mv": 0.16, "hf_mv": 0.06, "mains_mv": 0.021}   # same scale as the PTB-XL thresholds


def _bump(t: np.ndarray, center: float, width_s: float, amp: float) -> np.ndarray:
    return amp * np.exp(-0.5 * ((t - center) / width_s) ** 2)


def synthetic_ecg(pr_ms: float = 160, hr_bpm: float = 60, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """(x_lo (1000, 12) at 100 Hz, x_hi (5000, 12) at 500 Hz) in mV, sinus rhythm with the given PR.

    P onset sits about pr_ms before QRS onset: P is a 25-ms-wide bump, QRS a 10-ms-wide bump.
    """
    t = np.arange(10 * FS) / FS
    rr = 60 / hr_bpm
    beat = np.zeros_like(t)
    for r in np.arange(0.4, 10, rr):
        qrs_on = r - 0.025
        beat += _bump(t, qrs_on - pr_ms / 1000 + 0.04, 0.020, 0.15)      # P wave
        beat += _bump(t, r, 0.010, 1.2)                                  # QRS
        beat += _bump(t, r + 0.30, 0.045, 0.30)                          # T wave
    gains = np.array([0.8, 1.0, 0.4, -0.9, 0.3, 0.7, -0.6, 0.5, 0.9, 1.1, 1.0, 0.9])
    rng = np.random.default_rng(seed)
    x_hi = (beat[:, None] * gains[None, :] + rng.normal(0, 0.005, (len(t), 12))).astype(np.float32)
    return x_hi[::5].copy(), x_hi
