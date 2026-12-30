"""ECGFounder (a pre-trained foundation model) on PTB-XL fold 9, compared with Jev, XGBoost and the CNN.

What ECGFounder is (Li et al., NEJM AI 2025, arXiv 2410.04133):
  A 1D convolutional network (RegNet style, 30.8M parameters) trained by its authors on 10.7 million
  ECGs from the Harvard-Emory ECG Database, to output 150 cardiologist labels. It never saw our
  training folds. Input: 12 leads x 10 s at 500 Hz = 12 x 5000 numbers.
  Code (MIT): github.com/PKUDigitalHealth/ECGFounder. Weights: huggingface.co/PKUDigitalHealth/ECGFounder.

We use it in two ways:
  1. Zero-shot: its own 150 outputs, with no training on PTB-XL. Each of our 17 findings is mapped
     to the ECGFounder label(s) with the same meaning (FOUNDER_LABELS, fixed before looking at fold 9).
     Like Jev, this needs no training; unlike Jev, it reads the raw signal.
  2. New head (linear probing): the network is frozen. Each ECG goes through it once, and we keep the
     1024 numbers it computes just before its last layer (its "summary" of the ECG). On top of these,
     we train a new last layer: one logistic regression per finding, on folds 1-8.
     The regularization strength C is chosen on fold 8 (train on folds 1-7), then the head is
     refit on folds 1-8 with that C. Fold 9 is only used for the final score. Fold 10 is never read.

Pre-processing: ECGFounder's own steps (ecg_guardian.preprocess.founder_preprocess), as its authors ask.

Setup:  git clone https://github.com/PKUDigitalHealth/ECGFounder  $ECGFOUNDER_DIR/repo
        download 12_lead_ECGFounder.pth from Hugging Face into $ECGFOUNDER_DIR (default ~/data/ecgfounder)
Usage:  uv run python scripts/run_ecgfounder.py
Output: results/ecgfounder_fold9/ (summary.csv, per_record.csv, chart). The 1024 numbers per ECG are
        cached in ECG_CACHE_DIR, so a second run takes seconds.
"""

import logging
import sys
import time
import warnings
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from ecg_guardian import conduction_panel as cp, rhythm_panel as rp, structure_panel as sp  # noqa: E402
from ecg_guardian.config import CACHE_DIR, ECGFOUNDER_DIR, RESULTS_DIR  # noqa: E402
from ecg_guardian.labels import VAL_FOLD, assert_patient_disjoint, load_metadata  # noqa: E402
from ecg_guardian.preprocess import founder_preprocess  # noqa: E402
from ecg_guardian.signals import read_record  # noqa: E402
from run_boosting import auroc_ci, paired_diff_ci  # noqa: E402

logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)
PANELS = [("rhythm", rp, "tier1"), ("conduction", cp, "tier2"), ("structure", sp, "tier3")]
USED_FOLDS = tuple(range(1, 10))                    # folds 1-9; fold 10 is never read
C_GRID = (0.001, 0.01, 0.1, 1.0)

# Our finding -> ECGFounder labels with the same meaning (score = highest of their probabilities).
# Ischemia and ST depression have no exact ECGFounder label; the closest ones are used (approximate).
FOUNDER_LABELS = {
    "af": ["ATRIAL FIBRILLATION"],
    "pvc": ["PREMATURE VENTRICULAR COMPLEXES"],
    "pac": ["PREMATURE ATRIAL COMPLEXES"],
    "brady": ["SINUS BRADYCARDIA", "MARKED SINUS BRADYCARDIA"],
    "tachy": ["SINUS TACHYCARDIA"],
    "sinus_arrhythmia": ["WITH SINUS ARRHYTHMIA", "WITH MARKED SINUS ARRHYTHMIA"],
    "clbbb": ["LEFT BUNDLE BRANCH BLOCK"],
    "crbbb": ["RIGHT BUNDLE BRANCH BLOCK"],
    "irbbb": ["INCOMPLETE RIGHT BUNDLE BRANCH BLOCK"],
    "avb1": ["WITH 1ST DEGREE AV BLOCK", "WITH PROLONGED AV CONDUCTION"],
    "lafb": ["LEFT ANTERIOR FASCICULAR BLOCK"],
    "imi": ["INFERIOR INFARCT"],
    "asmi": ["ANTEROSEPTAL INFARCT", "SEPTAL INFARCT"],
    "ami": ["ANTERIOR INFARCT"],
    "lvh": ["LEFT VENTRICULAR HYPERTROPHY", "VOLTAGE CRITERIA FOR LEFT VENTRICULAR HYPERTROPHY"],
    "isch": ["NONSPECIFIC ST AND T WAVE ABNORMALITY", "NONSPECIFIC T WAVE ABNORMALITY",
             "WITH REPOLARIZATION ABNORMALITY"],
    "std": ["NONSPECIFIC ST ABNORMALITY", "NONSPECIFIC ST AND T WAVE ABNORMALITY"],
}
APPROXIMATE = {"isch", "std"}
SHORT = dict(af="Atrial fibrillation", pvc="PVC", pac="PAC", brady="Sinus bradycardia", tachy="Sinus tachycardia",
             sinus_arrhythmia="Sinus arrhythmia", clbbb="Complete LBBB", crbbb="Complete RBBB",
             irbbb="Incomplete RBBB", avb1="1st-degree AV block", lafb="LAFB", imi="Inferior MI (old)",
             asmi="Anteroseptal MI (old)", ami="Anterior MI (old)", lvh="LVH", isch="Ischemia", std="ST depression")


def load_founder(device):
    """ECGFounder with its pre-trained weights, frozen, returning (150 logits, 1024 features)."""
    sys.path.insert(0, str(ECGFOUNDER_DIR / "repo"))
    from net1d import Net1D
    from numpy._core.multiarray import scalar
    model = Net1D(in_channels=12, base_filters=64, ratio=1, filter_list=[64, 160, 160, 400, 400, 1024, 1024],
                  m_blocks_list=[2, 2, 2, 3, 3, 4, 4], kernel_size=16, stride=2, groups_width=16,
                  verbose=False, use_bn=False, use_do=False, n_classes=150, return_features=True)
    # weights_only=True: only tensors and plain values are read, no code. The file also holds a
    # few NumPy numbers (training metadata), which we allow by name.
    safe = [(scalar, "numpy.core.multiarray.scalar"), np.dtype, type(np.dtype("float64"))]
    with torch.serialization.safe_globals(safe):
        ckpt = torch.load(ECGFOUNDER_DIR / "12_lead_ECGFounder.pth", map_location="cpu", weights_only=True)
    model.load_state_dict(ckpt["state_dict"], strict=True)
    for p in model.parameters():
        p.requires_grad = False
    return model.eval().to(device)


def founder_outputs(db, device, batch=64):
    """(150 probabilities, 1024 features) for every ECG of db, cached on disk."""
    cache = CACHE_DIR / "ecgfounder_folds1-9.npz"
    if cache.exists():
        z = np.load(cache)
        if np.array_equal(z["ecg_id"], db.index.values):
            return z["prob"], z["feat"]
    model = load_founder(device)
    prob, feat, t0 = [], [], time.time()
    with ThreadPoolExecutor(8) as ex:
        for i in range(0, len(db), batch):
            files = db.filename_hr.iloc[i:i + batch]
            x = np.stack(list(ex.map(lambda f: founder_preprocess(read_record(f)), files)))
            with torch.no_grad():
                logits, f = model(torch.from_numpy(x).to(device))
            prob.append(torch.sigmoid(logits).cpu().numpy()); feat.append(f.cpu().numpy())
            if (i // batch) % 40 == 0:
                print(f"  {i + len(files):>6}/{len(db)} ECGs  ({time.time() - t0:.0f}s)", flush=True)
    prob, feat = np.concatenate(prob), np.concatenate(feat)
    np.savez(cache, ecg_id=db.index.values, prob=prob, feat=feat)
    return prob, feat


def fit_head(f_tr, y_tr, C):
    scaler = StandardScaler().fit(f_tr)
    lr = LogisticRegression(C=C, max_iter=3000).fit(scaler.transform(f_tr), y_tr)
    return lambda f: lr.predict_proba(scaler.transform(f))[:, 1]


def main():
    warnings.filterwarnings("ignore", category=UserWarning)
    device = "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"
    db = load_metadata(); assert_patient_disjoint(db)
    db = db[db.strat_fold.isin(USED_FOLDS)].sort_index()
    assert not (db.strat_fold == 10).any()
    print(f"ECGFounder on folds 1-9: {len(db)} ECGs, fold 10 not read | device: {device}")
    prob, feat = founder_outputs(db, device)

    tasks = [t.strip() for t in open(ECGFOUNDER_DIR / "repo" / "tasks.txt") if t.strip()]
    findings = [(panel, mod, k) for panel, mod, _ in PANELS for k in mod.FINDINGS]
    Y = np.array([[{**rp.labels(c), **cp.labels(c), **sp.labels(c)}[k] for _, _, k in findings]
                  for c in db.scp_codes], dtype=np.float32)
    fold = db.strat_fold.values
    test = fold == VAL_FOLD
    test_ids = db.index[test]

    xgb = pd.read_csv(RESULTS_DIR / "xgb_fold9" / "per_record.csv", index_col="ecg_id").loc[test_ids]
    cnn = pd.read_csv(RESULTS_DIR / "cnn_fold9" / "per_record.csv", index_col="ecg_id").loc[test_ids]
    rows, per = [], {"ecg_id": list(test_ids)}
    for j, (panel, mod, k) in enumerate(findings):
        tier = dict((p, t) for p, _, t in PANELS)[panel]
        jev = pd.read_csv(RESULTS_DIR / f"{tier}_fold9" / "per_record.csv", index_col="ecg_id").loc[test_ids]
        y = Y[:, j]; known = ~np.isnan(y)

        # 1. zero-shot: highest probability among the mapped ECGFounder labels
        zero = prob[:, [tasks.index(t) for t in FOUNDER_LABELS[k]]].max(axis=1)

        # 2. new head: choose C on fold 8 (trained on folds 1-7), then refit on folds 1-8
        tr, st = known & (fold <= 7), known & (fold == 8)
        auc_c = {C: roc_auc_score(y[st], fit_head(feat[tr], y[tr], C)(feat[st])) for C in C_GRID}
        best_c = max(auc_c, key=auc_c.get)
        learn = known & (fold <= 8)
        head = fit_head(feat[learn], y[learn], best_c)(feat)

        keep = known[test]
        yt = y[test][keep].astype(int)
        ph, pz = head[test][keep], zero[test][keep]
        pj, pb, pc = (jev[f"jev_{k}"].values[keep], xgb[f"boost_{k}"].values[keep], cnn[f"cnn_{k}"].values[keep])
        per[f"y_{k}"], per[f"head_{k}"], per[f"zero_{k}"] = y[test], head[test], zero[test]
        h_lo, h_hi = auroc_ci(yt, ph); z_lo, z_hi = auroc_ci(yt, pz)
        row = {"type": panel, "finding": k, "name": mod.FINDINGS[k][1], "n_test_pos": int(yt.sum()),
               "jev_auroc": roc_auc_score(yt, pj), "xgb_auroc": roc_auc_score(yt, pb),
               "cnn_auroc": roc_auc_score(yt, pc),
               "zero_auroc": roc_auc_score(yt, pz), "zero_lo": z_lo, "zero_hi": z_hi,
               "head_auroc": roc_auc_score(yt, ph), "head_lo": h_lo, "head_hi": h_hi,
               "head_C": best_c, "zero_approximate": k in APPROXIMATE}
        for name, a, b in [("head_minus_jev", ph, pj), ("head_minus_xgb", ph, pb), ("head_minus_cnn", ph, pc),
                           ("zero_minus_jev", pz, pj)]:
            row[f"{name}_lo"], row[f"{name}_hi"] = paired_diff_ci(yt, a, b)
        rows.append(row)
        print(f"  {k:<17} zero-shot {row['zero_auroc']:.3f}   new head {row['head_auroc']:.3f}  (C={best_c})", flush=True)

    t = pd.DataFrame(rows).set_index("finding")
    verdict = lambda d, a, b: np.where(t[f"{d}_lo"] > 0, a, np.where(t[f"{d}_hi"] < 0, b, "tie"))  # noqa: E731
    t["head_vs_jev"] = verdict("head_minus_jev", "ECGFounder", "Jev")
    t["head_vs_xgb"] = verdict("head_minus_xgb", "ECGFounder", "XGBoost")
    t["head_vs_cnn"] = verdict("head_minus_cnn", "ECGFounder", "CNN")
    t["zero_vs_jev"] = verdict("zero_minus_jev", "ECGFounder", "Jev")
    out_dir = RESULTS_DIR / "ecgfounder_fold9"; out_dir.mkdir(parents=True, exist_ok=True)
    t.to_csv(out_dir / "summary.csv"); pd.DataFrame(per).to_csv(out_dir / "per_record.csv", index=False)

    cols = ["jev_auroc", "zero_auroc", "xgb_auroc", "cnn_auroc", "head_auroc"]
    pd.set_option("display.width", 220); pd.set_option("display.precision", 3)
    print("\n" + t[["type", "n_test_pos"] + cols + ["zero_vs_jev", "head_vs_xgb", "head_vs_cnn"]].to_string())
    print("\nmean AUROC by type:\n" + t.groupby("type", sort=False)[cols].mean().to_string())
    chart(t, cols, out_dir / "all_models.png")
    print(f"\nsaved: {out_dir}")


def chart(t, cols, path):
    """Colored table: one row per finding, one column per model, best value of each row in bold."""
    heads = [("Jev", "no training"), ("ECGFounder", "zero-shot"), ("XGBoost", "measurements"),
             ("CNN", "from scratch"), ("ECGFounder", "+ new head")]
    cmap = plt.get_cmap("RdYlGn"); lo, hi = 0.75, 1.0
    fig, ax = plt.subplots(figsize=(10, 10.5))
    x0 = [2.3 + 0.95 * i for i in range(len(cols))]
    ax.set_xlim(0, x0[-1] + 1); ax.set_ylim(len(t) + 3.4, -1.3); ax.axis("off")
    for x, (top, sub) in zip(x0, heads):
        ax.text(x + 0.45, -0.85, top, ha="center", va="center", fontsize=11, weight="bold")
        ax.text(x + 0.45, -0.3, sub, ha="center", va="center", fontsize=9, color="#555")
    y, prev = 0, None
    for k, r in t.iterrows():
        if r["type"] != prev:
            ax.text(0, y + 0.5, r["type"].capitalize(), fontsize=13, weight="bold", color="#2a78d6", va="center")
            ax.plot([0, x0[-1] + 0.95], [y + 0.95] * 2, color="#2a78d6", lw=1); y += 1; prev = r["type"]
        mark = " *" if r["zero_approximate"] else ""
        ax.text(0.15, y + 0.5, f"{SHORT[k]}{mark}  (n={r['n_test_pos']})", fontsize=10, va="center")
        best = max(r[c] for c in cols)
        for x, c in zip(x0, cols):
            v = r[c]
            ax.add_patch(plt.Rectangle((x, y + 0.06), 0.9, 0.88, color=cmap(0.15 + 0.8 * min(max((v - lo) / (hi - lo), 0), 1))))
            ax.text(x + 0.45, y + 0.5, f"{v:.3f}", ha="center", va="center", fontsize=11,
                    weight="bold" if v == best else "normal")
        y += 1
    ax.text(0, y + 0.9, "AUROC on PTB-XL fold 9 (higher is better; red = weaker, green = stronger). Bold = best of the row.\n"
            "* ECGFounder has no exact label for this finding; zero-shot uses the closest labels.", fontsize=9.5,
            va="top", color="#444")
    ax.set_title("All models on 17 ECG findings (PTB-XL fold 9)", fontsize=14, weight="bold", pad=4)
    fig.savefig(path, dpi=200, bbox_inches="tight", facecolor="white"); plt.close(fig)


if __name__ == "__main__":
    main()
