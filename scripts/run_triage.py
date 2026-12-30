"""Layers 1 and 2 together: how many ECGs does the simple rule leave unclear, and how many mistakes does it make?

Reads data/ecgfounder_probs.csv and data/xgboost_probs.csv (both trained on folds 1-7). The limits are set on
fold 8 and measured on fold 9. Nothing is sent anywhere and no language model is used.

Usage: .venv/Scripts/python.exe scripts/run_triage.py
Output: results/triage/ (summary.csv, per_finding.csv, limits.json, fold8.json and fold9.json with the unclear findings)
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from ecg_guardian.agent_findings import FINDINGS, NAMES, label  # noqa: E402
from ecg_guardian.config import PROJECT_DIR, RESULTS_DIR  # noqa: E402
from ecg_guardian.labels import load_metadata  # noqa: E402
from ecg_guardian.triage import NO, UNCLEAR, YES, decide, find_limits, score  # noqa: E402

SETTINGS = {"strict": (0.02, 0.05), "middle": (0.05, 0.10), "loose": (0.10, 0.20)}   # (max missed, max wrong "yes")
MAIN = "middle"                                                                      # fixed before looking at fold 9
RULES = {"ECGFounder alone": ("ecgfounder",), "ECGFounder + XGBoost agree": ("ecgfounder", "xgboost")}


def main():
    db = load_metadata()
    P = {m: pd.read_csv(PROJECT_DIR / "data" / f"{m}_probs.csv", index_col="ecg_id")[list(FINDINGS)] for m in ("ecgfounder", "xgboost")}
    ids = {f: db[db.strat_fold == f].sort_index().index for f in (8, 9)}
    Y = {f: np.array([[label(c, k) for k in FINDINGS] for c in db.loc[ids[f]].scp_codes]) for f in ids}
    p = {f: {m: P[m].loc[ids[f]].values for m in P} for f in ids}
    out = RESULTS_DIR / "triage"
    out.mkdir(parents=True, exist_ok=True)

    rows, keep = [], None
    for rule, models in RULES.items():
        for name, (missed, wrong) in SETTINGS.items():
            limits = [find_limits(Y[8][:, j], [p[8][m][:, j] for m in models], missed, wrong) for j in range(len(FINDINGS))]
            answers = {f: np.column_stack([decide([p[f][m][:, j] for m in models], *limits[j]) for j in range(len(FINDINGS))]) for f in ids}
            s = score(Y[9], answers[9])
            rng, n = np.random.default_rng(0), len(ids[9])
            boot = [(answers[9][i] == UNCLEAR).any(axis=1).mean() for i in (rng.integers(0, n, n) for _ in range(1000))]
            rows.append({"rule": rule, "setting": name, **s, "sent_lo": np.percentile(boot, 2.5), "sent_hi": np.percentile(boot, 97.5)})
            if name == MAIN and len(models) == 2:
                keep = limits, answers
    table = pd.DataFrame(rows)
    table.to_csv(out / "summary.csv", index=False)
    pd.set_option("display.width", 220)
    print(f"fold 9: {len(ids[9])} ECGs, {int(np.nansum(Y[9]))} findings present\n" + table.round(3).to_string(index=False))

    limits, answers = keep
    a, y = answers[9], Y[9]
    per = pd.DataFrame({"present": np.nansum(y, 0).astype(int), "unclear": (a == UNCLEAR).sum(0),
                        "missed": ((a == NO) & (y == 1)).sum(0), "false_alarms": ((a == YES) & (y == 0)).sum(0),
                        "present_among_unclear": ((a == UNCLEAR) & (y == 1)).sum(0),
                        "low": [l for l, _ in limits], "high": [h for _, h in limits]}, index=list(FINDINGS))
    per.to_csv(out / "per_finding.csv")
    print(f"\nECGFounder + XGBoost agree, {MAIN} setting, each finding alone\n" + per.round(3).to_string())
    counts = (a == UNCLEAR).sum(1)
    print("\nECGs by number of unclear findings:", {int(k): int(v) for k, v in zip(*np.unique(counts, return_counts=True))})
    (out / "limits.json").write_text(json.dumps({k: {"name": NAMES[k], "low": l, "high": h} for k, (l, h) in zip(FINDINGS, limits)}, indent=1))
    for f in ids:                              # for layer 3; no labels in these files
        (out / f"fold{f}.json").write_text(json.dumps({int(e): [k for k, v in zip(FINDINGS, r) if v == UNCLEAR]
                                                       for e, r in zip(ids[f], answers[f])}))


if __name__ == "__main__":
    main()
