"""Decision 2 against ECGFounder and XGBoost on the unclear fold 8 cases of ECGFounder's weakest diseases.

Ranges: 95%, resampling patients. 'adds' = does it improve ECGFounder + XGBoost, weights learned on other patients.
Usage: .venv/Scripts/python.exe scripts/compare_hard.py      Output: results/decision_tools/hard_comparison.csv
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from scipy.stats import rankdata
from sklearn.model_selection import GroupKFold

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from ecg_guardian.agent_findings import label  # noqa: E402
from ecg_guardian.combine import log_odds  # noqa: E402
from ecg_guardian.config import PROJECT_DIR, RESULTS_DIR  # noqa: E402
from ecg_guardian.labels import load_metadata  # noqa: E402

def auc(y, p):          # same as sklearn's roc_auc_score, much faster
    n = y.sum(); return (rankdata(p)[y == 1].sum() - n * (n + 1) / 2) / (n * (len(y) - n))


out = RESULTS_DIR / "decision_tools"; db = load_metadata(); read = lambda p: pd.read_csv(p, index_col=0); D2 = ["cases", "focused_past", "picture", "zoom"]
T = {"ECGFounder": read(PROJECT_DIR / "data/ecgfounder_probs.csv"), "XGBoost": read(PROJECT_DIR / "data/xgboost_probs.csv"), **{k: read(out / f"hard_{k}.csv") for k in ["similar", *D2]}}
rng = np.random.default_rng(0); pd.set_option("display.width", 230); scores, ranges = [], []
for f in T["cases"].columns:
    s = T["cases"][f].dropna(); y = np.array([label(db.at[i, "scp_codes"], f) for i in s.index], float); ids = s.index[~np.isnan(y)]; y = y[~np.isnan(y)]
    S = {k: t.loc[ids, f].values for k, t in T.items()}; _, g = np.unique(db.loc[ids, "patient_id"].values, return_inverse=True)

    def learned(cols):
        X, p = np.column_stack([log_odds(S[c]) for c in cols]), np.empty(len(y))
        for tr, te in GroupKFold(10, shuffle=True, random_state=0).split(X, groups=g):
            p[te] = LogisticRegression(C=1.0).fit(X[tr], y[tr]).decision_function(X[te])
        return p
    S["EF+XGB"] = learned(["ECGFounder", "XGBoost"])
    for k in D2:
        S["+" + k] = learned(["ECGFounder", "XGBoost", k])
    where = [np.flatnonzero(g == k) for k in range(g.max() + 1)]
    boots = [np.concatenate([where[k] for k in rng.integers(0, len(where), len(where))]) for _ in range(300)]; boots = [b for b in boots if 0 < y[b].sum() < len(b)]
    A = {k: np.array([auc(y[b], v[b]) for b in boots]) for k, v in S.items()}
    scores.append({"finding": f, "n": len(y), "present": int(y.sum()), **{k: auc(y, v) for k, v in S.items()}})
    for k in D2:
        r = {"finding": f, "version": k, "AUROC": auc(y, S[k])}
        for name, a, b in (("vs ECGFounder", k, "ECGFounder"), ("vs XGBoost", k, "XGBoost"), ("adds to EF+XGB", "+" + k, "EF+XGB")):
            lo, hi = np.percentile(A[a] - A[b], [2.5, 97.5]); r[name] = f"{auc(y, S[a]) - auc(y, S[b]):+.2f} [{lo:+.2f},{hi:+.2f}] {'BETTER' if lo > 0 else 'worse' if hi < 0 else '-'}"
        ranges.append(r)
s = pd.DataFrame(scores).set_index("finding"); s.to_csv(out / "hard_comparison.csv", float_format="%.4f"); r = pd.DataFrame(ranges).set_index(["finding", "version"]); r.to_csv(out / "hard_ranges.csv")
print(s.round(2).to_string(), "\n\nmean", s.drop(columns=["n", "present"]).mean().round(3).to_dict(), "\n\n" + r.round(2).to_string())
