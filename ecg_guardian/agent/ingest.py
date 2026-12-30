"""Read an ECG file given by a person (no label), and prepare it for the agent's tools.

Accepted: a WFDB pair (.hea + .dat, the PTB-XL format), or a CSV with one column per lead, in mV.
Any sampling rate from 100 Hz; at least 10 seconds; the first 10 seconds are used.
"""

import re
import tempfile
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import wfdb
from scipy.signal import resample

from ..config import FS_HI, FS_LO, LEADS, RECORD_SECONDS
from ..features import (bad_lead_mask, early_beat_explained, early_beat_shape, p_wave_consistency, quality_features, r_peaks,
                        rhythm_window_features)
from ..morphology import lead_measures, morphology
from ..preprocess import filter_ecg, founder_preprocess, standardize
from .brain import AGENT_DIR
from .findings import KEYS


def _arrange(x: np.ndarray, names: list[str], fs: float) -> np.ndarray:
    """(samples, 12) at 500 Hz, in our lead order. Raises ValueError with a message a person can act on."""
    at = {str(n).strip().upper(): i for i, n in enumerate(names)}
    missing = [l for l in LEADS if l.upper() not in at]
    if missing:
        raise ValueError(f"Missing leads: {', '.join(missing)}. The file needs these 12: {', '.join(LEADS)}.")
    if fs < FS_LO:
        raise ValueError(f"The sampling rate is {fs:g} Hz; at least {FS_LO} Hz is needed.")
    n = int(round(RECORD_SECONDS * fs))
    if len(x) < n:
        raise ValueError(f"The ECG lasts {len(x) / fs:.1f} s; {RECORD_SECONDS} s are needed.")
    x = np.asarray(x, float)[:n, [at[l.upper()] for l in LEADS]]
    if not np.isfinite(x).all():
        raise ValueError("The file has missing or non-numeric values.")
    if np.abs(x).max() > 30:
        raise ValueError("Values above 30: the signal must be in mV (not in µV).")
    if (x.std(axis=0) == 0).all():
        raise ValueError("The signal is flat.")
    out = RECORD_SECONDS * FS_HI
    return (x if len(x) == out else resample(x, out)).astype(np.float32)


def read_wfdb(hea: bytes, dat: bytes) -> np.ndarray:
    """The header names its signal file; we use our own name, so it can never point to another file."""
    lines = [l for l in hea.decode("ascii", "replace").splitlines() if l.strip() and not l.startswith("#")]
    if not lines or len(lines[0].split()) < 3 or "/" in lines[0].split()[0]:
        raise ValueError("This .hea file is not a simple WFDB header.")
    first = lines[0].split(); lines[0] = " ".join(["ecg", *first[1:]])
    signals = [re.sub(r"^\S+", "ecg.dat", l) for l in lines[1:1 + int(first[1])]]
    with tempfile.TemporaryDirectory() as d:
        (Path(d) / "ecg.hea").write_text("\n".join([lines[0], *signals]) + "\n"); (Path(d) / "ecg.dat").write_bytes(dat)
        x, info = wfdb.rdsamp(str(Path(d) / "ecg"))
    return _arrange(x, info["sig_name"], info["fs"])


def read_csv(file, fs: float) -> np.ndarray:
    t = pd.read_csv(file)
    return _arrange(t.apply(pd.to_numeric, errors="coerce").values, list(t.columns), fs)


def measure(x_hi: np.ndarray, x_lo: np.ndarray, thresholds: dict) -> dict:
    """The same measurements as scripts/run_panel.py (rhythm, morph, leads), for one ECG."""
    peaks = r_peaks(x_lo); whole = rhythm_window_features(peaks, 0, 10)
    n_early, sim = early_beat_shape(x_hi, peaks)
    return {"morph": morphology(x_hi, peaks), "leads": lead_measures(x_hi, peaks),
            "rhythm": {"hr": whole["hr_bpm"], "p_cons": p_wave_consistency(x_hi, peaks), "explained": early_beat_explained(peaks),
                       "n_early": n_early, "early_sim": sim, "n_bad": int(bad_lead_mask(quality_features(x_hi), thresholds).sum()),
                       "irregularity": float(np.nan_to_num(max(whole["rr_cv"], whole["rr_rmssd_norm"]), nan=0.0))}}


def to_low(x_hi: np.ndarray) -> np.ndarray:
    return resample(x_hi, RECORD_SECONDS * FS_LO).astype(np.float32)


class Student:
    """Our CNN, trained by scripts/run_student.py. Input: one ECG at 100 Hz, in mV."""
    def __init__(self, network):
        saved = torch.load(AGENT_DIR / "student.pt", map_location="cpu", weights_only=True)
        network.load_state_dict(saved["state"]); self.net = network.eval()
        self.mean, self.std = saved["mean"].numpy(), saved["std"].numpy()

    def __call__(self, x_lo: np.ndarray) -> dict:
        x = standardize(filter_ecg(np.array(x_lo)[None], FS_LO), self.mean, self.std)
        with torch.no_grad():
            p = torch.sigmoid(self.net(torch.from_numpy(x).permute(0, 2, 1)))[0].numpy()
        return dict(zip(KEYS, p.astype(float)))


@lru_cache(maxsize=1)
def _founder():
    from run_ecgfounder import load_founder          # scripts/ is on the path of every entry point
    return load_founder("cpu")


def founder_features(x_hi: np.ndarray) -> np.ndarray:
    """ECGFounder's 1,024 numbers for one new ECG."""
    with torch.no_grad():
        return _founder()(torch.from_numpy(founder_preprocess(x_hi)[None]))[1][0].numpy()
