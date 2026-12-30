"""When may the system answer alone? One number per ECG: the chance that at least one of its 17 answers is wrong.

If that chance is under the limit, the system answers alone; otherwise the ECG goes to the cardiologist, whose answer (the true label) is taken as correct.
The limit is chosen on group 8 and then only checked on group 9.
"""
import numpy as np


def risk(p: np.ndarray) -> np.ndarray:
    """Chance of at least one wrong answer, as if the 17 answers were independent. Only used to rank ECGs and set the limit."""
    return 1 - np.prod(1 - np.minimum(p, 1 - p), axis=1)


def mistakes(p: np.ndarray, y: np.ndarray) -> np.ndarray:
    """(ECGs, findings): True where the yes/no answer differs from the label. An uncertain label (nan) is never counted as a mistake."""
    return ((p > .5) != (y == 1)) & ~np.isnan(y)


def limit_for(r: np.ndarray, bad: np.ndarray, target: float) -> float:
    """The highest limit at which at most `target` of the ECGs answered alone have a mistake (r: risk, bad: any mistake in this ECG)."""
    o = np.argsort(r, kind="stable"); share = np.cumsum(bad[o]) / np.arange(1, len(o) + 1); last = np.r_[r[o][1:] != r[o][:-1], True]      # equal risks cannot be split
    ok = np.flatnonzero((share <= target) & last)
    return float(r[o][ok[-1]]) if len(ok) else -1.0


def curve(r: np.ndarray, bad: np.ndarray, shares: np.ndarray) -> np.ndarray:
    o = np.argsort(r, kind="stable"); c = np.cumsum(bad[o]); n = np.maximum((shares * len(r)).round().astype(int), 1)
    return c[n - 1] / n


def resamples(patients: np.ndarray, times: int, seed: int = 0):
    """Draw whole patients with replacement: ECGs of one person are not independent."""
    u, inv = np.unique(patients, return_inverse=True); o = np.argsort(inv, kind="stable"); at = np.split(o, np.cumsum(np.bincount(inv))[:-1]); rng = np.random.default_rng(seed)
    for _ in range(times):
        yield np.concatenate([at[i] for i in rng.integers(0, len(u), len(u))])


def interval(values) -> tuple[float, float]:
    v = np.asarray(values, float); return tuple(np.nanpercentile(v, [2.5, 97.5])) if np.isfinite(v).any() else (np.nan, np.nan)
