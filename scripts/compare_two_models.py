"""ECGFounder alone against XGBoost alone, finding by finding, on fold 8. Ranges: 95%, resampling patients.

same400 = the ECGs Decision 2 was tested on (unclear findings); unclear = every unclear finding in fold 8; all = every fold 8 ECG.
Usage: .venv/Scripts/python.exe scripts/compare_two_models.py     Output: results/decision_tools/two_models_<scope>.csv
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score as auc

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from ecg_guardian.agent_findings import FINDINGS, label  # noqa: E402
from ecg_guardian.config import PROJECT_DIR, RESULTS_DIR  # noqa: E402
from ecg_guardian.labels import load_metadata  # noqa: E402

out = RESULTS_DIR / "decision_tools"; db = load_metadata(); read = lambda p: pd.read_csv(p, index_col=0)
E, X = read(PROJECT_DIR / "data/ecgfounder_probs.csv"), read(PROJECT_DIR / "data/xgboost_probs.csv")
D = {"D2 text": read(out / "fold8_cases.csv"), "D2 picture": read(out / "fold8_picture.csv")}
unclear = {int(k): v for k, v in json.loads((RESULTS_DIR / "triage/fold8.json").read_text()).items()}
fold8 = list(db.index[db.strat_fold == 8]); rng = np.random.default_rng(0); pd.set_option("display.width", 200)
for scope, ids in (("same400", list(D["D2 text"].index)), ("unclear", fold8), ("all", fold8)):
    rows = []
    for f in FINDINGS:
        use = [i for i in ids if scope == "all" or f in unclear.get(i, [])]
        y = np.array([label(db.at[i, "scp_codes"], f) for i in use], float); ok = ~np.isnan(y)
        use, y = np.array(use, int)[ok], y[ok]; pos = int(y.sum()); r = {"finding": f, "n": len(y), "present": pos}
        if min(pos, len(y) - pos) >= 5:
            e, x = E.loc[use, f].values, X.loc[use, f].values
            if scope == "same400":
                r |= {k: auc(y, t.loc[use, f]) for k, t in D.items()}
            _, g = np.unique(db.loc[use, "patient_id"].values, return_inverse=True); where = [np.flatnonzero(g == k) for k in range(g.max() + 1)]
            diff = []
            for _ in range(300):
                b = np.concatenate([where[k] for k in rng.integers(0, len(where), len(where))])
                if 0 < y[b].sum() < len(b):
                    diff.append(auc(y[b], e[b]) - auc(y[b], x[b]))
            lo, hi = np.percentile(diff, [2.5, 97.5])
            r |= {"ECGFounder": auc(y, e), "XGBoost": auc(y, x), "difference": auc(y, e) - auc(y, x), "lo": lo, "hi": hi,
                  "better": "ECGFounder" if lo > 0 else "XGBoost" if hi < 0 else "can't tell"}
        rows.append(r)
    t = pd.DataFrame(rows).set_index("finding"); t.to_csv(out / f"two_models_{scope}.csv", float_format="%.4f")
    print(f"\n{scope}: mean ECGFounder {t.ECGFounder.mean():.3f}, XGBoost {t.XGBoost.mean():.3f}\n" + t.round(2).to_string(na_rep=""), flush=True)
