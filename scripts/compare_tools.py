"""Which tools help on the unclear findings, and how good is the combined probability?

Uses only the findings that the simple rule left unclear, on the ECGs from scripts/run_tools.py. Everything is
cross-validated by patient: weights are learned on 9/10 of the patients and measured on the other 1/10.
Fold 8 only: fold 9 stays untouched for the check at the end.

Usage: .venv/Scripts/python.exe scripts/compare_tools.py
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from ecg_guardian.agent_findings import FINDINGS, label  # noqa: E402
from ecg_guardian.combine import Combiner  # noqa: E402
from ecg_guardian.config import PROJECT_DIR, RESULTS_DIR  # noqa: E402
from ecg_guardian.labels import load_metadata  # noqa: E402

E, X, W, P = "ecgfounder", "xgboost", "windows", "picture"
SETS = {"ECGFounder": [E], "ECGFounder + XGBoost": [E, X], "ECGFounder + windows": [E, W], "ECGFounder + picture": [E, P],
        "ECGFounder + windows + picture": [E, W, P], "all four": [E, X, W, P], "windows only": [W], "picture only": [P]}


def main():
    db = load_metadata(); out = RESULTS_DIR / "decision_tools"
    T = {E: pd.read_csv(PROJECT_DIR / "data/ecgfounder_probs.csv", index_col=0), X: pd.read_csv(PROJECT_DIR / "data/xgboost_probs.csv", index_col=0),
         W: pd.read_csv(out / "fold8_windows.csv", index_col=0), P: pd.read_csv(out / "fold8_picture.csv", index_col=0)}
    unclear = json.loads((RESULTS_DIR / "triage/fold8.json").read_text())
    rows = [(i, f, label(db.at[i, "scp_codes"], f), db.at[i, "patient_id"], *(T[t].at[i, f] for t in T)) for i in T[P].index for f in unclear[str(i)]]
    d = pd.DataFrame(rows, columns=["ecg_id", "finding", "y", "patient", *T]).dropna(subset=["y"]).reset_index(drop=True)
    d["patient"] = d.patient.astype(int)
    y, f = d.y.values, d.finding.map({k: j for j, k in enumerate(FINDINGS)}).values
    print(f"{d.ecg_id.nunique()} ECGs, {len(d)} unclear findings, {int(y.sum())} of them present\n")

    prob = {}
    for name, tools in SETS.items():
        p = np.empty(len(d))
        for tr, te in GroupKFold(10, shuffle=True, random_state=0).split(d, groups=d.patient):
            p[te] = Combiner().fit(d[tools].values[tr], f[tr], y[tr], len(FINDINGS)).predict(d[tools].values[te], f[te])
        prob[name] = p
    loss = {n: -(y * np.log(p) + (1 - y) * np.log(1 - p)) for n, p in prob.items()}
    # settled = surest answers first, for as long as at most 10% of them are wrong
    def settled(p, y):
        o = np.argsort(np.minimum(p, 1 - p)); wrong = np.cumsum(((p >= .5) != y)[o]); n = np.arange(1, len(o) + 1)
        ok = np.flatnonzero(wrong <= .10 * n); return (ok[-1] + 1) / len(o) if len(ok) else 0.0

    patients = d.patient.unique(); where = {q: g.index.values for q, g in d.groupby("patient")}; rng = np.random.default_rng(0)
    boots = [np.concatenate([where[q] for q in rng.choice(patients, len(patients))]) for _ in range(1000)]
    base, table = "ECGFounder", []
    for n, p in prob.items():
        diff = [(loss[base][b] - loss[n][b]).mean() for b in boots]
        gain = [settled(p[b], y[b]) - settled(prob[base][b], y[b]) for b in boots]
        table.append({"tools": n, "AUROC": roc_auc_score(y, p), "log loss": loss[n].mean(), "better than ECGFounder by": (loss[base] - loss[n]).mean(),
                      "lo": np.percentile(diff, 2.5), "hi": np.percentile(diff, 97.5), "settled at 10% wrong": settled(p, y),
                      "gain lo": np.percentile(gain, 2.5), "gain hi": np.percentile(gain, 97.5)})
    table = pd.DataFrame(table).set_index("tools"); table.to_csv(out / "comparison_fold8.csv")
    pd.set_option("display.width", 220); print(table.round(3).to_string())

    best = prob["ECGFounder + windows + picture"]
    print("\nDoes the probability mean what it says? (three tools)")
    for a, b in zip((0, .1, .25, .5, .75, .9), (.1, .25, .5, .75, .9, 1.01)):
        k = (best >= a) & (best < b)
        if k.any(): print(f"  says {a:.0%}-{min(b, 1):.0%}: {k.sum():4d} findings, really present {y[k].mean():.0%}")
    c = Combiner().fit(d[[E, W, P]].values, f, y, len(FINDINGS))
    print("\ntrust in each tool:", dict(zip([E, W, P], c.w.round(2).tolist())))
    raw = d.assign(**{t: d[t] for t in T}).groupby("finding").apply(lambda g: pd.Series({"n": len(g), "present": int(g.y.sum()),
        **{t: roc_auc_score(g.y, g[t]) if 5 <= g.y.sum() <= len(g) - 5 else np.nan for t in T}}), include_groups=False)
    print("\neach tool alone, AUROC per finding (blank: too few cases)\n" + raw.round(2).to_string(na_rep=""))


if __name__ == "__main__":
    main()
