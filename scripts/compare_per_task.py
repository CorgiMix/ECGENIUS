"""Is Decision 2 better or worse than the trained models, finding by finding? Fold 8.

Text = "cases" (numbers + guide + similar ECGs), picture = "picture" (whole ECG): the versions that answered every finding.
Ranges: 95%, resampling patients. Usage: .venv/Scripts/python.exe scripts/compare_per_task.py
Output: results/decision_tools/per_task_{unclear,all}.csv
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score as auc

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from ecg_guardian.agent_findings import FINDINGS, label  # noqa: E402
from ecg_guardian.combine import log_odds  # noqa: E402
from ecg_guardian.config import PROJECT_DIR, RESULTS_DIR  # noqa: E402
from ecg_guardian.labels import load_metadata  # noqa: E402

out = RESULTS_DIR / "decision_tools"; db = load_metadata(); read = lambda p: pd.read_csv(p, index_col=0)
T = {"D2 text": read(out / "fold8_cases.csv"), "D2 picture": read(out / "fold8_picture.csv"), "similar": read(out / "fold8_lookup.csv"),
     "ECGFounder": read(PROJECT_DIR / "data/ecgfounder_probs.csv"), "XGBoost": read(PROJECT_DIR / "data/xgboost_probs.csv")}
ids = list(T["D2 text"].index); unclear = json.loads((RESULTS_DIR / "triage/fold8.json").read_text()); rng = np.random.default_rng(0)
pd.set_option("display.width", 220)
for scope in ("unclear", "all"):
    rows = []
    for f in FINDINGS:
        use = [i for i in ids if scope == "all" or f in unclear[str(i)]]
        y = np.array([label(db.at[i, "scp_codes"], f) for i in use]); ok = ~np.isnan(y)
        use, y = [i for i, k in zip(use, ok) if k], y[ok]; pos = int(y.sum())
        if min(pos, len(y) - pos) < 5:
            rows.append({"finding": f, "n": len(y), "present": pos}); continue
        S = {t: T[t].loc[use, f].values for t in T}; S["EF+XGB"] = (log_odds(S["ECGFounder"]) + log_odds(S["XGBoost"])) / 2
        pat = db.loc[use, "patient_id"].values; where = {p: np.flatnonzero(pat == p) for p in np.unique(pat)}; keys = list(where)
        boots = [np.concatenate([where[k] for k in rng.choice(keys, len(keys))]) for _ in range(300)]
        boots = [b for b in boots if 0 < y[b].sum() < len(b)]
        r = {"finding": f, "n": len(y), "present": pos, **{t: auc(y, s) for t, s in S.items()}}
        for a in ("D2 text", "D2 picture"):
            lo, hi = np.percentile([auc(y[b], S[a][b]) - auc(y[b], S["EF+XGB"][b]) for b in boots], [2.5, 97.5])
            r[a + " vs EF+XGB"] = f"{r[a] - r['EF+XGB']:+.2f} [{lo:+.2f}, {hi:+.2f}] " + ("WORSE" if hi < 0 else "BETTER" if lo > 0 else "can't tell")
        rows.append(r)
    t = pd.DataFrame(rows).set_index("finding"); t.to_csv(out / f"per_task_{scope}.csv", float_format="%.4f")
    print(f"\n{scope.upper()}\n" + t.round(2).to_string(na_rep=""))
