"""ECG pre-processing for the models that read the raw signal (CNN from scratch, ECGFounder).

Steps, in order:
  1. High-pass filter at 0.5 Hz: removes baseline wander (the slow up-and-down movement of the line,
     caused by breathing and body movement). Zero-phase (filtfilt), so the waves are not shifted in time.
  2. Low-pass filter: removes fast noise (muscle, electrical). At 100 Hz the PTB-XL files are already
     low-pass filtered by the down-sampling, so this step is only needed at 500 Hz.
  3. Notch filter at 50 Hz: removes power-line noise (Germany uses 50 Hz). Only possible at 500 Hz;
     at 100 Hz, 50 Hz is the highest frequency that can be represented at all.
  4. Standardize each lead: subtract the mean and divide by the standard deviation. The mean and std
     come from the training ECGs only (for the CNN: folds 1-7), never from the check or test ECGs.

Signals are arrays of shape (n_ecgs, n_samples, 12), leads in the PTB-XL order (config.LEADS).
"""

import numpy as np
from scipy.signal import butter, iirnotch, sosfiltfilt, filtfilt


def highpass(x: np.ndarray, fs: float, cutoff: float = 0.5, order: int = 2) -> np.ndarray:
    sos = butter(order, cutoff, btype="highpass", fs=fs, output="sos")
    return sosfiltfilt(sos, x, axis=-2).astype(np.float32)


def lowpass(x: np.ndarray, fs: float, cutoff: float, order: int = 4) -> np.ndarray:
    sos = butter(order, cutoff, btype="lowpass", fs=fs, output="sos")
    return sosfiltfilt(sos, x, axis=-2).astype(np.float32)


def notch(x: np.ndarray, fs: float, freq: float = 50.0, q: float = 30.0) -> np.ndarray:
    b, a = iirnotch(freq, q, fs=fs)
    return filtfilt(b, a, x, axis=-2).astype(np.float32)


def filter_ecg(x: np.ndarray, fs: float) -> np.ndarray:
    """Steps 1-3 for the given sampling rate."""
    x = highpass(x, fs)
    if fs >= 250:                       # 500 Hz signals: also remove fast noise and power-line noise
        x = notch(lowpass(x, fs, cutoff=100.0), fs, freq=50.0)
    return x


def lead_stats(x_train: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Mean and std of each lead over the training ECGs (step 4). Shapes (12,)."""
    return x_train.mean(axis=(0, 1)), x_train.std(axis=(0, 1))


def standardize(x: np.ndarray, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    return ((x - mean) / std).astype(np.float32)
