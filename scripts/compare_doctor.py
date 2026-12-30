"""Do better instructions help Decision 2, and which equation combines the scores best? Fold 8, unclear findings only.

Weights are always learned on 9/10 of the patients and measured on the other 1/10. Many versions are compared on the
same ECGs, so the best one looks a little better than it is: confirm the choice on fold 9.
Usage: .venv/Scripts/python.exe scripts/compare_doctor.py
Output: results/decision_tools/instructions_fold8.csv and equations_fold8.csv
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
from ecg_guardian.combine import Combiner, log_odds  # noqa: E402
from ecg_guardian.config import PROJECT_DIR, RESULTS_DIR  # noqa: E402
from ecg_guardian.labels import load_metadata  # noqa: E402

E, X = "ecgfounder", "xgboost"
AI = sys.argv[1:] or ["windows", "picture", "numbers", "guide", "cases"]
pd.set_option("display.width", 200)


def main():
    db = load_metadata(); out = RESULTS_DIR / "decision_tools"
    read = lambda p: pd.read_csv(p, index_col=0)
    T = {E: read(PROJECT_DIR / "data/ecgfounder_probs.csv"), X: read(PROJECT_DIR / "data/xgboost_probs.csv"),
         **{t: read(out / f"fold8_{t}.csv") for t in dict.fromkeys([*AI, "cases", "lookup"])}}
    unclear = json.loads((RESULTS_DIR / "triage/fold8.json").read_text())
    d = pd.DataFrame([(i, f, label(db.at[i, "scp_codes"], f), int(db.at[i, "patient_id"]), *(T[t].at[i, f] for t in T))
                      for i in T["cases"].index for f in unclear[str(i)]], columns=["ecg_id", "finding", "y", "patient", *T]).dropna(subset=["y"]).reset_index(drop=True)
    y, f = d.y.values, d.finding.map({k: j for j, k in enumerate(FINDINGS)}).values
    folds = list(GroupKFold(10, shuffle=True, random_state=0).split(d, groups=d.patient))
    where = {q: g.index.values for q, g in d.groupby("patient")}; patients = list(where); rng = np.random.default_rng(0)
    boots = [np.concatenate([where[q] for q in rng.choice(patients, len(patients))]) for _ in range(1000)]
    nll = lambda p: -(y * np.log(p) + (1 - y) * np.log(1 - p))
    ci = lambda diff: np.percentile([diff[b].mean() for b in boots], [2.5, 97.5])
    auc_ci = lambda p, q: np.percentile([roc_auc_score(y[b], p[b]) - roc_auc_score(y[b], q[b]) for b in boots], [2.5, 97.5])

    def learned(tools):
        p = np.empty(len(d))
        for tr, te in folds:
            p[te] = Combiner().fit(d[tools].values[tr], f[tr], y[tr], len(FINDINGS)).predict(d[tools].values[te], f[te])
        return p

    print(f"{d.ecg_id.nunique()} ECGs, {len(d)} unclear findings, {int(y.sum())} present\n\n1) INSTRUCTIONS")
    base = learned([E, X]); rows = []
    for t in [*AI, "lookup"]:
        alone, added = learned([t]), learned([E, X, t]); gain = nll(base) - nll(added); lo, hi = ci(gain); a, b = auc_ci(added, base)
        rows.append({"version": t, "AUROC alone": roc_auc_score(y, alone), "AUROC with EF+XGB": roc_auc_score(y, added), "gain lo": a, "gain hi": b,
                     "log loss gain": gain.mean(), "lo": lo, "hi": hi})
    rows.append({"version": "(ECGFounder + XGBoost)", "AUROC with EF+XGB": roc_auc_score(y, base)})
    r = pd.DataFrame(rows).set_index("version"); r.to_csv(out / ("instructions_fold8.csv" if len(sys.argv) == 1 else "instructions_fold8_" + "_".join(AI) + ".csv")); print(r.round(3).to_string(na_rep=""))
    for p, q in [(t, q) for t in AI for q in ("cases", "lookup") if t != q]:
        a, b = learned([p]), learned([q]); print(f"  {p} vs {q}, alone: AUROC {roc_auc_score(y, a) - roc_auc_score(y, b):+.3f}, 95% range {auc_ci(a, b).round(3)}")

    print("\n2) EQUATIONS for ECGFounder + XGBoost")
    train = db[db.strat_fold <= 7].scp_codes
    share = np.array([np.nanmean([label(c, k) for c in train]) for k in FINDINGS]); L = log_odds(d[[E, X]].values); s = lambda z: 1 / (1 + np.exp(-z))
    eq = {"average of probabilities": np.clip(d[[E, X]].mean(axis=1).values, .005, .995), "average of log-odds": s(L.mean(1)),
          "Bayes, tools independent": s(L.sum(1) - np.log(share / (1 - share))[f]), "learned weights (ours)": base}
    rows = []
    for n, p in eq.items():
        lo, hi = ci(nll(p) - nll(base)); bins = np.digitize(p, [.1, .25, .5, .75, .9])
        rows.append({"equation": n, "AUROC": roc_auc_score(y, p), "log loss": nll(p).mean(), "worse than ours by lo": lo, "hi": hi,
                     "average miss of the stated %": sum(abs(p[bins == k].mean() - y[bins == k].mean()) * (bins == k).mean() for k in np.unique(bins)),
                     "says on average": p.mean(), "really": y.mean()})
    r = pd.DataFrame(rows).set_index("equation"); r.to_csv(out / "equations_fold8.csv"); print(r.round(3).to_string())
    print("\nours, stated vs real:")
    for a, b in zip((0, .1, .25, .5, .75, .9), (.1, .25, .5, .75, .9, 1.01)):
        k = (base >= a) & (base < b); print(f"  {a:.0%}-{min(b, 1):.0%}: {k.sum():4d} findings, stated {base[k].mean():.0%}, present {y[k].mean():.0%}")


if __name__ == "__main__":
    main()
