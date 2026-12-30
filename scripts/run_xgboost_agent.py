"""XGBoost second opinion for the Hermes agent -> data/xgboost_probs.csv (folds 8 and 9).

Same measurements and same settings as scripts/run_boosting.py, but trained on folds 1-7 instead of 1-8,
because the agent learns on fold 8. Fold 10 needs --final.

The measurements are recomputed with the current code and saved as features_agent1_fold<N>.pkl. The older
features_f4 files were made before the P-wave measurement was improved, so they are not used.

Usage: .venv/Scripts/python.exe scripts/run_xgboost_agent.py
"""
import argparse
import os
import pickle
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ["TQDM_DISABLE"] = "1"             # one progress bar per worker process would be unreadable
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from ecg_guardian.agent_findings import FINDINGS, label  # noqa: E402
from ecg_guardian.config import CACHE_DIR, PROJECT_DIR, RESULTS_DIR  # noqa: E402
from ecg_guardian.labels import load_metadata  # noqa: E402
from ecg_guardian.metrics import aurocs  # noqa: E402
from ecg_guardian.signals import load_lo_all  # noqa: E402
from run_boosting import MODELS, _NoProgress, to_row  # noqa: E402
from run_feasibility import quality_thresholds  # noqa: E402
from run_panel import compute_features  # noqa: E402

VERSION = "agent1"                           # change this when the measurement code changes
WORKERS = 4
PART = 400                                   # ECGs per piece of work


def measure_part(ids: list[int]) -> dict:
    db = load_metadata()
    return compute_features(db.loc[ids], db, load_lo_all(db), quality_thresholds(db), _NoProgress())


def fold_table(db, fold: int, pool) -> pd.DataFrame:
    path = CACHE_DIR / f"features_{VERSION}_fold{fold}.pkl"
    ids = [int(i) for i in db[db.strat_fold == fold].sort_index().index]
    if path.exists():
        F = pickle.loads(path.read_bytes())  # safe: written only by this script, on this machine
    else:
        t, F = time.time(), {}
        for part in pool.map(measure_part, [ids[i:i + PART] for i in range(0, len(ids), PART)]):
            F.update(part)
        path.write_bytes(pickle.dumps(F))
        print(f"  measured fold {fold}: {len(ids)} ECGs in {time.time() - t:.0f} s", flush=True)
    if set(F) != set(ids):
        raise ValueError(f"{path} does not hold exactly the ECGs of fold {fold}; delete it and run again")
    return pd.DataFrame([to_row(F[i]) for i in ids], index=pd.Index(ids, name="ecg_id"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--final", action="store_true", help="also write fold 10, once, at the very end")
    a = ap.parse_args()
    db = load_metadata()
    load_lo_all(db)                          # make sure the shared 100 Hz file exists before the workers start
    folds = range(1, 11 if a.final else 10)
    with ProcessPoolExecutor(WORKERS) as pool:
        X = {f: fold_table(db, f, pool) for f in folds}
    Y = {f: np.array([[label(c, k) for k in FINDINGS] for c in db.loc[X[f].index].scp_codes]) for f in folds}

    x_train, y_train = pd.concat([X[f] for f in range(1, 8)]), np.concatenate([Y[f] for f in range(1, 8)])
    targets = [f for f in folds if f >= 8]
    out = {f: pd.DataFrame(index=X[f].index) for f in targets}
    for j, k in enumerate(FINDINGS):
        known = ~np.isnan(y_train[:, j])     # uncertain labels are left out
        model = MODELS["xgb"][1]().fit(x_train[known], y_train[known, j].astype(int))
        for f in targets:
            out[f][k] = model.predict_proba(X[f])[:, 1]
    dest = PROJECT_DIR / "data" / "xgboost_probs.csv"
    dest.parent.mkdir(exist_ok=True)
    pd.concat(out.values()).to_csv(dest, float_format="%.6f")

    table = pd.DataFrame({"n_pos": np.nansum(Y[9], 0).astype(int), "auroc": aurocs(Y[9], out[9].values)}, index=list(FINDINGS))
    (RESULTS_DIR / "xgboost_agent_fold9").mkdir(parents=True, exist_ok=True)
    table.to_csv(RESULTS_DIR / "xgboost_agent_fold9" / "summary.csv")
    print("\nfold 9 (trained on folds 1-7)\n" + table.round(3).to_string())
    print(f"mean AUROC {table.auroc.mean():.4f}\nsaved: {dest}")


if __name__ == "__main__":
    main()
