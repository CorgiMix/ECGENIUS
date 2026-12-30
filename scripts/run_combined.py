"""The final probability: ECGFounder + XGBoost, combined with logistic regression weights per disease.

Learned on the unclear findings of fold 8, then checked once on the unclear findings of fold 9. The method, its settings
(ecg_guardian/combine.py) and the two cut-offs are fixed on fold 8. Cut-offs: answer "no" while at most 5% of those answers
are wrong, "yes" while at most 10% are wrong, judged on fold 8 patients the weights had not seen.

Usage: .venv/Scripts/python.exe scripts/run_combined.py
Output: results/combined/ (weights.json, fold9_per_disease.csv, fold9_honesty.csv, fold9_probs.csv)
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.model_selection import GroupKFold

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from ecg_guardian.agent_findings import FINDINGS, NAMES, label  # noqa: E402
from ecg_guardian.combine import Combiner  # noqa: E402
from ecg_guardian.config import PROJECT_DIR, RESULTS_DIR  # noqa: E402
from ecg_guardian.labels import load_metadata  # noqa: E402

MODELS = ["ecgfounder", "xgboost"]; MAX_WRONG_NO, MAX_WRONG_YES = .05, .10
out = RESULTS_DIR / "combined"; out.mkdir(parents=True, exist_ok=True)
db = load_metadata(); P = {m: pd.read_csv(PROJECT_DIR / f"data/{m}_probs.csv", index_col="ecg_id") for m in MODELS}


def auc(y, p):
    n = y.sum(); return (rankdata(p)[y == 1].sum() - n * (n + 1) / 2) / (n * (len(y) - n))


def cases(fold):
    u = json.loads((RESULTS_DIR / f"triage/fold{fold}.json").read_text())
    d = pd.DataFrame([(int(i), f, int(db.at[int(i), "patient_id"]), label(db.at[int(i), "scp_codes"], f), *(P[m].at[int(i), f] for m in MODELS))
                      for i, fs in u.items() for f in fs], columns=["ecg_id", "finding", "patient", "y", *MODELS]).dropna(subset=["y"]).reset_index(drop=True)
    return d, d.finding.map({k: j for j, k in enumerate(FINDINGS)}).values


def cut_offs(p, y):
    o = np.argsort(p); n = np.arange(1, len(p) + 1)
    lo = np.flatnonzero(np.cumsum(y[o]) <= MAX_WRONG_NO * n); hi = np.flatnonzero(np.cumsum(1 - y[o][::-1]) <= MAX_WRONG_YES * n)
    return (p[o][lo[-1]] if len(lo) else -1.0), (p[o][::-1][hi[-1]] if len(hi) else 2.0)


a, fa = cases(8); X, y = a[MODELS].values, a.y.values
held = np.empty(len(a))
for tr, te in GroupKFold(10, shuffle=True, random_state=0).split(X, groups=a.patient):
    held[te] = Combiner().fit(X[tr], fa[tr], y[tr], len(FINDINGS)).predict(X[te], fa[te])
no, yes = cut_offs(held, y); model = Combiner().fit(X, fa, y, len(FINDINGS))
(out / "weights.json").write_text(json.dumps({"no_below": no, "yes_above": yes, "weights": {
    f: {"name": NAMES[f], **dict(zip(MODELS, (model.w + model.d[j]).round(4).tolist())), "b": round(float(model.b[j]), 4)} for j, f in enumerate(FINDINGS)}}, indent=1))
print(f"learned on fold 8: {len(a)} unclear findings, {int(y.sum())} present. No below {no:.3f}, yes above {yes:.3f}")

b, fb = cases(9); yb = b.y.values; b["combined"] = model.predict(b[MODELS].values, fb); b.drop(columns=["y", "patient"]).to_csv(out / "fold9_probs.csv", index=False)
assert not set(a.patient) & set(b.patient)
rng = np.random.default_rng(0); rows = []
for j, f in enumerate(FINDINGS):
    d = b[b.finding == f]; t = d.y.values; r = {"finding": f, "n": len(d), "present": int(t.sum()), "w_ecgfounder": (model.w + model.d[j])[0], "w_xgboost": (model.w + model.d[j])[1]}
    if min(t.sum(), len(t) - t.sum()) >= 5:
        S = {k: d[k].values for k in [*MODELS, "combined"]}; _, g = np.unique(d.patient, return_inverse=True); where = [np.flatnonzero(g == k) for k in range(g.max() + 1)]
        B = [np.concatenate([where[k] for k in rng.integers(0, len(where), len(where))]) for _ in range(500)]; B = [q for q in B if 0 < t[q].sum() < len(q)]
        r |= {k: auc(t, s) for k, s in S.items()}
        for m in MODELS:
            lo, hi = np.percentile([auc(t[q], S["combined"][q]) - auc(t[q], S[m][q]) for q in B], [2.5, 97.5])
            r["vs " + m] = f"[{lo:+.2f},{hi:+.2f}] {'BETTER' if lo > 0 else 'WORSE' if hi < 0 else '-'}"
    rows.append(r)
t = pd.DataFrame(rows).set_index("finding"); t.to_csv(out / "fold9_per_disease.csv", float_format="%.4f"); pd.set_option("display.width", 200)
print(f"\nCHECK on fold 9: {b.ecg_id.nunique()} ECGs, {len(b)} unclear findings, {int(yb.sum())} present\n" + t.round(2).to_string(na_rep=""))
print("mean:", t[[*MODELS, "combined"]].mean().round(3).to_dict())

p = b.combined.values; e = np.array([0, .1, .25, .5, .75, .9, 1.01]); k = np.digitize(p, e[1:-1])
h = pd.DataFrame([{"says": f"{e[i]:.0%}-{min(e[i + 1], 1):.0%}", "findings": (k == i).sum(), "stated": p[k == i].mean(), "present": yb[k == i].mean()} for i in range(6) if (k == i).any()])
h.to_csv(out / "fold9_honesty.csv", index=False); print("\n" + h.round(3).to_string(index=False)); print(f"average gap {(abs(h.stated - h.present) * h.findings).sum() / len(p):.3f}")
N, Y = p <= no, p >= yes; left = b[~(N | Y)]; total = int((db.strat_fold == 9).sum())
print(f"\nsettled: 'no' {N.sum()} ({yb[N].mean():.1%} wrong), 'yes' {Y.sum()} ({1 - yb[Y].mean() if Y.any() else 0:.1%} wrong), {(N | Y).mean():.1%} of the unclear findings")
print(f"ECGs with something unclear: {b.ecg_id.nunique()} -> {left.ecg_id.nunique()} of {total} ({b.ecg_id.nunique() / total:.1%} -> {left.ecg_id.nunique() / total:.1%}); questions per such ECG {len(left) / max(left.ecg_id.nunique(), 1):.1f}")
