"""ECGFounder + our own last layer for the 17 findings -> data/ecgfounder_probs.csv, used by the Hermes agent.

Folds: the last layer learns on folds 1-7 only, because the agent learns on fold 8 and is checked on fold 9.
       Its one setting (weight decay) is chosen by learning on 1-6 and scoring fold 7. Fold 10 needs --final.
Steps: 1. run the frozen network once per ECG and save its 1024 features (one file per fold, reused later)
       2. train one linear layer on those features (logistic regression, uncertain labels left out)
       3. write the probabilities for folds 8 and 9

Usage: .venv/Scripts/python.exe scripts/run_ecgfounder.py [--time-only]
       (not `uv run`: it would replace the GPU build of PyTorch with the CPU one)
"""
import argparse
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from ecg_guardian import ecgfounder as ef  # noqa: E402
from ecg_guardian.agent_findings import FINDINGS, label  # noqa: E402
from ecg_guardian.config import CACHE_DIR, PROJECT_DIR, RESULTS_DIR  # noqa: E402
from ecg_guardian.labels import af_label, load_metadata  # noqa: E402
from ecg_guardian.metrics import aurocs  # noqa: E402
from ecg_guardian.signals import read_record  # noqa: E402

BATCH = 64
WORKERS = 4                                  # each worker process needs its own memory; keep this small
DECAYS = (1e-4, 1e-3, 1e-2, 1e-1)


def load_batch(paths: list[str]) -> np.ndarray:
    return np.stack([ef.preprocess(read_record(p)) for p in paths])


def run_network(rows: pd.DataFrame, model, pool, device: str) -> tuple[np.ndarray, np.ndarray]:
    paths = list(rows.filename_hr)
    batches = [paths[i:i + BATCH] for i in range(0, len(paths), BATCH)]
    feats, af = [], []
    with torch.inference_mode(), torch.autocast(device, enabled=device == "cuda"):
        # submit a few batches at a time, so prepared signals never pile up in memory
        for i in range(0, len(batches), WORKERS * 2):
            for x in pool.map(load_batch, batches[i:i + WORKERS * 2]):
                f, out = model(torch.from_numpy(x).to(device))
                feats.append(f.float().cpu().numpy()); af.append(out[:, ef.AF_OUTPUT].float().cpu().numpy())
    return np.concatenate(feats), np.concatenate(af)


def fold_features(db, fold: int, model, pool, device) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    path = CACHE_DIR / f"ecgfounder_features_fold{fold}.npz"
    rows = db[db.strat_fold == fold].sort_index()
    if path.exists():
        z = np.load(path)
        if np.array_equal(z["ids"], rows.index.values):
            return z["ids"], z["features"], z["af"]
    t = time.time()
    feats, af = run_network(rows, model, pool, device)
    if not np.isfinite(feats).all():
        raise ValueError(f"fold {fold}: the network returned values that are not numbers")
    np.savez(path, ids=rows.index.values, features=feats, af=af)
    print(f"  fold {fold}: {len(rows)} ECGs in {time.time() - t:.0f} s", flush=True)
    return rows.index.values, feats, af


def fit_head(x: np.ndarray, y: np.ndarray, decay: float, device: str):
    """Logistic regression for all findings at once. Returns a function: features -> probabilities."""
    mean, std = x.mean(0), x.std(0) + 1e-6
    X = torch.tensor((x - mean) / std, dtype=torch.float32, device=device)
    Y = torch.tensor(np.nan_to_num(y), dtype=torch.float32, device=device)
    known = torch.tensor(~np.isnan(y), dtype=torch.float32, device=device)
    W = torch.zeros(X.shape[1], Y.shape[1], device=device, requires_grad=True)
    b = torch.zeros(Y.shape[1], device=device, requires_grad=True)
    opt = torch.optim.LBFGS([W, b], max_iter=300, history_size=20, line_search_fn="strong_wolfe")

    def loss():
        opt.zero_grad()
        ce = torch.nn.functional.binary_cross_entropy_with_logits(X @ W + b, Y, reduction="none")
        value = ((ce * known).sum(0) / known.sum(0)).sum() + decay * (W ** 2).sum()
        value.backward()
        return value
    opt.step(loss)
    W, b = W.detach().cpu().numpy(), b.detach().cpu().numpy()
    return lambda z: 1 / (1 + np.exp(-(((z - mean) / std) @ W + b)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--time-only", action="store_true", help="time 640 ECGs and check the AF output, then stop")
    ap.add_argument("--final", action="store_true", help="also write fold 10, once, at the very end")
    a = ap.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    db = load_metadata()
    model = ef.load_model(device)

    with ProcessPoolExecutor(WORKERS) as pool:
        if a.time_only:
            from sklearn.metrics import roc_auc_score
            rows = db[db.strat_fold == 1].sort_index().iloc[:640]
            run_network(rows.iloc[:BATCH * WORKERS], model, pool, device)     # warm up
            t = time.time(); _, af = run_network(rows, model, pool, device); dt = time.time() - t
            n = int((db.strat_fold <= 9).sum())
            print(f"{device}: {len(rows) / dt:.0f} ECGs/s -> folds 1-9 ({n} ECGs) in about {n * dt / len(rows) / 60:.1f} min")
            print(f"authors' own AF output, AUROC on these ECGs: {roc_auc_score(rows.scp_codes.map(af_label), af):.3f}")
            return
        folds = range(1, 11 if a.final else 10)
        data = {f: fold_features(db, f, model, pool, device) for f in folds}

    Y = {f: np.array([[label(c, k) for k in FINDINGS] for c in db.loc[data[f][0]].scp_codes]) for f in folds}
    stack = lambda fs: (np.concatenate([data[f][1] for f in fs]), np.concatenate([Y[f] for f in fs]))
    x_in, y_in = stack(range(1, 7))
    scores = {d: aurocs(Y[7], fit_head(x_in, y_in, d, device)(data[7][1])).mean() for d in DECAYS}
    best = max(scores, key=scores.get)
    print("fold 7 mean AUROC by weight decay:", {d: round(s, 4) for d, s in scores.items()}, "-> use", best)

    predict = fit_head(*stack(range(1, 8)), best, device)
    out = []
    for f in [f for f in folds if f >= 8]:
        out.append(pd.DataFrame(predict(data[f][1]), columns=list(FINDINGS), index=pd.Index(data[f][0], name="ecg_id")))
    dest = PROJECT_DIR / "data" / "ecgfounder_probs.csv"
    dest.parent.mkdir(exist_ok=True)
    pd.concat(out).to_csv(dest, float_format="%.6f")

    table = pd.DataFrame({"n_pos": np.nansum(Y[9], 0).astype(int), "auroc": aurocs(Y[9], out[1].values)}, index=list(FINDINGS))
    (RESULTS_DIR / "ecgfounder_fold9").mkdir(parents=True, exist_ok=True)
    table.to_csv(RESULTS_DIR / "ecgfounder_fold9" / "summary.csv")
    print("\nfold 9 (head trained on folds 1-7)\n" + table.round(3).to_string())
    print(f"mean AUROC {table.auroc.mean():.4f}\nsaved: {dest}")


if __name__ == "__main__":
    main()
