"""The models behind the agent, and how they learn.

Split:  base models learn on folds 1-6; fold 7 is the stream of new ECGs the agent learns from;
        fold 8 sets the doubt cut-off and accepts or refuses an update; fold 9 is the exam. Fold 10 is never read.
ECGFounder is frozen; only its head (one logistic regression per finding) learns.
"""

from dataclasses import dataclass, field

import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

from ..config import CACHE_DIR
from .findings import KEYS

AGENT_DIR = CACHE_DIR / "agent"
BASE_FOLDS, STREAM_FOLD, GATE_FOLD, EXAM_FOLD = tuple(range(1, 7)), 7, 8, 9
C = 0.001              # strong regularization: the value fold 8 chose for most findings in run_ecgfounder.py


def fit_heads(F, Y, c=C) -> list:
    """One (scaler, logistic regression) per finding. NaN labels are left out for that finding."""
    heads = []
    for j in range(Y.shape[1]):
        ok = ~np.isnan(Y[:, j])
        s = StandardScaler().fit(F[ok])
        heads.append((s, LogisticRegression(C=c, max_iter=3000).fit(s.transform(F[ok]), Y[ok, j])))
    return heads


def predict(heads, F) -> np.ndarray:
    return np.column_stack([lr.predict_proba(s.transform(F))[:, 1] for s, lr in heads])


def doubt(P) -> np.ndarray:
    """0 = sure, 0.5 = no idea."""
    return np.minimum(P, 1 - P)


def choose_doubt_cutoff(P, Y, target=0.10) -> float:
    """Highest cut-off such that, once every doubtful finding is answered by the cardiologist,
    at most `target` of the ECGs still contain a mistake."""
    d, bad = doubt(P), ~np.isnan(Y) & ((P > 0.5) != (Y == 1))
    cuts = np.unique(np.quantile(d, np.linspace(0.5, 1, 1001)))
    ok = [c for c in cuts if (bad & (d < c)).any(axis=1).mean() <= target]
    return float(max(ok)) if ok else 0.0


def macro_auroc(P, Y) -> float:
    return float(np.mean([roc_auc_score(Y[m, j], P[m, j]) for j in range(Y.shape[1]) for m in [~np.isnan(Y[:, j])]]))


@dataclass
class Brain:
    heads: list
    xgb: list                 # second opinion, from the measurements
    cutoff: float
    version: int = 0
    history: list = field(default_factory=list)

    def founder(self, feat) -> dict:
        return dict(zip(KEYS, predict(self.heads, np.atleast_2d(feat))[0].astype(float)))

    def second_opinion(self, row) -> dict:
        return {k: float(m.predict_proba(np.atleast_2d(row))[0, 1]) for k, m in zip(KEYS, self.xgb)}

    def save(self):
        AGENT_DIR.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, AGENT_DIR / f"brain_v{self.version}.joblib")

    @staticmethod
    def load(version: int | None = None) -> "Brain":
        """Safe to unpickle: written only by save() on this machine, in our own cache folder."""
        files = {int(p.stem.split("_v")[1]): p for p in AGENT_DIR.glob("brain_v*.joblib")}
        if not files:
            raise SystemExit("No agent model yet. Run: uv run python scripts/run_agent.py build")
        return joblib.load(files[max(files) if version is None else version])


def learn(brain: Brain, F_base, Y_base, F_new, Y_new, F_gate, Y_gate) -> tuple[Brain | None, dict]:
    """Retrain with the cardiologist's answers (Y_new: NaN where no answer was given).
    The new version is kept only if it scores better on the gate fold: the agent cannot make itself worse there."""
    heads = fit_heads(np.vstack([F_base, F_new]), np.vstack([Y_base, Y_new]))
    old, new = macro_auroc(predict(brain.heads, F_gate), Y_gate), macro_auroc(P := predict(heads, F_gate), Y_gate)
    info = {"from_version": brain.version, "answers": int((~np.isnan(Y_new)).sum()), "gate_auroc_before": old,
            "gate_auroc_after": new, "accepted": new > old}
    if new <= old:
        return None, info
    return Brain(heads, brain.xgb, choose_doubt_cutoff(P, Y_gate), brain.version + 1, [*brain.history, info]), info
