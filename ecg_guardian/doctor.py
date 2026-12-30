"""Decision 2 with exact numbers, doctor guidance and a memory of past ECGs. Three versions, one step apart:

  numbers  exact measurements and Lauren's questions with fixed cut-offs (ecg_guardian/decision.py)
  guide    the same measurements, but each question carries that finding's entry in knowledge/doctor_guide.json
  cases    guide + for each finding, how often cardiologists reported it in the most similar past ECGs
"""
import json
from functools import lru_cache

import numpy as np

from .agent_findings import FINDINGS, MEASUREMENTS, NAMES, QUESTIONS
from .config import PROJECT_DIR
from .decision_tools import MODEL
from .structure_panel import numbers

INTRO = ("You help a cardiologist read ECGs. Below are automatic measurements of one 10-second 12-lead ECG; they can be slightly off. "
         "For each question give the probability that a cardiologist would report the finding. A value close to a cut-off belongs near "
         "the middle, a value far from it near 0 or 1. Weigh all the evidence, for and against.\n")
K = 50
# the measurements that make two ECGs "similar" for each finding
SIMILAR_BY = {
    "af": ("irregularity", "p_cons", "explained", "hr"), "pvc": ("n_early", "early_sim", "irregularity"),
    "pac": ("n_early", "early_sim", "irregularity", "p_cons"), "brady": ("hr", "p_cons", "irregularity"),
    "tachy": ("hr", "p_cons", "irregularity"), "sinus_arrhythmia": ("irregularity", "p_cons", "explained", "hr"),
    "clbbb": ("qrs_ms", "v1_net", "i_initial", "v6_initial"), "crbbb": ("qrs_ms", "v1_net", "v1_late_r", "i_terminal", "v6_terminal"),
    "irbbb": ("qrs_ms", "v1_late_r", "v1_net", "i_terminal", "v6_terminal"), "avb1": ("pr_ms", "p_cons", "hr"),
    "lafb": ("axis_deg", "qrs_ms", "i_initial", "inf_q"), "imi": ("inf_q", "axis_deg", "qrs_ms", "t_inv_n"),
    "asmi": ("as_q", "r_v2v3", "sokolow", "qrs_ms"), "ami": ("ant_q", "r_v2v3", "as_q", "qrs_ms"),
    "lvh": ("sokolow", "st_min", "t_inv_n", "axis_deg"), "isch": ("t_inv_n", "st_dep_n", "st_min", "qrs_ms", "sokolow"),
    "std": ("st_min", "st_dep_n", "t_inv_n", "sokolow"),
}


@lru_cache
def guide() -> dict:
    g = json.loads((PROJECT_DIR / "knowledge" / "doctor_guide.json").read_text(encoding="utf-8"))
    return {f: g[f]["guide"] for f in FINDINGS}


def flat(features: dict) -> dict:
    """One ECG from run_panel.compute_features as plain numbers (nan = not measurable)."""
    leads = {} if features["leads"] is None else numbers(features["leads"])
    return {**leads, **features["rhythm"], **(features["morph"] or {})}


class Memory:
    """Past ECGs with the cardiologists' answers. Build it from training folds only."""

    def __init__(self, features: list[dict], labels: dict[str, np.ndarray]):
        keys = sorted({k for ks in SIMILAR_BY.values() for k in ks})
        X = np.array([[r.get(k, np.nan) for k in keys] for r in map(flat, features)], float)
        self.col = {k: j for j, k in enumerate(keys)}
        self.mid, self.scale = np.nanmedian(X, 0), np.nanstd(X, 0) + 1e-9
        self.X, self.labels = self._prepare(X), labels

    def _prepare(self, X):
        return np.where(np.isfinite(X), np.clip((X - self.mid) / self.scale, -4, 4), 5.0)     # 5 = "not measurable"

    def look_up(self, features: dict) -> dict[str, tuple[int, float]]:
        """{finding: (how many of the K most similar past ECGs had it, share of all past ECGs that had it)}"""
        r = flat(features)
        q = self._prepare(np.array([[r.get(k, np.nan) for k in self.col]], float))[0]
        out = {}
        for f, ks in SIMILAR_BY.items():
            c, y = [self.col[k] for k in ks], self.labels[f]
            known = np.flatnonzero(~np.isnan(y))
            d = ((self.X[np.ix_(known, c)] - q[c]) ** 2).sum(1)
            out[f] = (int(y[known[np.argpartition(d, K)[:K]]].sum()), float(y[known].mean()))
        return out


def request(measurements: dict, past: dict | None = None) -> dict:
    facts = {name: measurements[k] for k, (name, _) in MEASUREMENTS.items()}
    questions = {}
    for f in FINDINGS:
        text = QUESTIONS[f].split("?")[0] + "? Guide: " + guide()[f]
        if past is not None:
            n, share = past[f]
            text += (f" Past ECGs: of the {K} most similar ones, cardiologists reported {NAMES[f]} in {n}; "
                     f"in all past ECGs it is {100 * share:.1f}%.")
        questions[f] = {"type": "noul", "instructions": text}
    return {"model": MODEL, "input": INTRO + json.dumps(facts, indent=1), "questions": questions}
