"""CNN trained from scratch on the raw ECG signal, compared with Jev and XGBoost on fold 9.

Data:   PTB-XL 100 Hz signals, 12 leads x 10 s = 12 x 1000 numbers per ECG.
Split:  learns on folds 1-7; fold 8 decides when to stop training (early stopping); fold 9 is the
        test, scored once with the best model. Fold 10 is never touched. A neural network needs its
        own validation set to know when to stop; XGBoost did not, because its settings were fixed.
Pre-processing (ecg_guardian/preprocess.py): 0.5 Hz high-pass filter, then each lead standardized
        with the mean and std of the training ECGs.

Model (a small 1D ResNet, the same family as the best models of the PTB-XL benchmark):
  stem:   convolution (64 filters, width 15) -> batch norm -> ReLU -> max pool (1000 -> 500 time steps)
  body:   5 residual blocks; each block = 2 convolutions (width 7) + a shortcut that adds the input
          back, so the signal can skip a block. Channels 64 -> 128 -> 256, time 500 -> 250 -> 125.
  head:   average and maximum over time -> dropout -> one linear layer with 17 outputs.
  output: 17 probabilities (sigmoid), one per finding. One ECG can have several findings
          (multi-label), so the outputs are independent, not a softmax.
Loss:   binary cross-entropy per finding; uncertain labels (likelihood < 50) are masked out.
All settings are fixed in advance, not tuned on fold 9.

Usage:  uv run python scripts/run_cnn.py
Output: results/cnn_fold9/ (summary.csv, per_record.csv, training_log.csv, cnn.pt, chart)
"""

import logging
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402
from torch import nn  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from ecg_guardian import conduction_panel as cp, rhythm_panel as rp, structure_panel as sp  # noqa: E402
from ecg_guardian.config import FS_LO, RESULTS_DIR  # noqa: E402
from ecg_guardian.labels import VAL_FOLD, assert_patient_disjoint, load_metadata  # noqa: E402
from ecg_guardian.preprocess import filter_ecg, lead_stats, standardize  # noqa: E402
from ecg_guardian.report import BLUE, INK, INK2, ORANGE, YELLOW, SURFACE  # noqa: E402
from ecg_guardian.signals import load_lo_all  # noqa: E402
from run_boosting import auroc_ci, paired_diff_ci  # noqa: E402

logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)
PANELS = [("rhythm", rp, "tier1"), ("conduction", cp, "tier2"), ("structure", sp, "tier3")]
LEARN_FOLDS, STOP_FOLD = tuple(range(1, 8)), 8
SETTINGS = dict(batch=128, lr=1e-3, weight_decay=1e-2, max_epochs=40, patience=6, dropout=0.3, seed=0)


class ResBlock(nn.Module):
    def __init__(self, c_in, c_out, stride):
        super().__init__()
        self.conv1 = nn.Conv1d(c_in, c_out, 7, stride=stride, padding=3, bias=False)
        self.bn1 = nn.BatchNorm1d(c_out)
        self.conv2 = nn.Conv1d(c_out, c_out, 7, padding=3, bias=False)
        self.bn2 = nn.BatchNorm1d(c_out)
        self.skip = (nn.Identity() if c_in == c_out and stride == 1 else
                     nn.Sequential(nn.Conv1d(c_in, c_out, 1, stride=stride, bias=False), nn.BatchNorm1d(c_out)))

    def forward(self, x):
        out = torch.relu(self.bn1(self.conv1(x)))
        return torch.relu(self.bn2(self.conv2(out)) + self.skip(x))


class ECGResNet(nn.Module):
    def __init__(self, n_out=17, dropout=0.3):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv1d(12, 64, 15, padding=7, bias=False), nn.BatchNorm1d(64),
                                  nn.ReLU(), nn.MaxPool1d(2))
        self.body = nn.Sequential(ResBlock(64, 64, 1), ResBlock(64, 128, 2), ResBlock(128, 128, 1),
                                  ResBlock(128, 256, 2), ResBlock(256, 256, 1))
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(512, n_out))

    def forward(self, x):                       # x: (batch, 12, time)
        h = self.body(self.stem(x))
        h = torch.cat([h.mean(dim=-1), h.amax(dim=-1)], dim=1)
        return self.head(h)                     # logits; sigmoid gives probabilities


def masked_bce(logits, y):
    mask = ~torch.isnan(y)
    return nn.functional.binary_cross_entropy_with_logits(logits[mask], y[mask])


def predict(model, x, device, batch=512):
    model.eval(); out = []
    with torch.no_grad():
        for i in range(0, len(x), batch):
            xb = torch.from_numpy(x[i:i + batch]).permute(0, 2, 1).to(device)
            out.append(torch.sigmoid(model(xb)).cpu().numpy())
    return np.concatenate(out)


def macro_auroc(y, p):
    s = [roc_auc_score(y[~np.isnan(y[:, j]), j], p[~np.isnan(y[:, j]), j]) for j in range(y.shape[1])]
    return float(np.mean(s))


def main():
    torch.manual_seed(SETTINGS["seed"]); np.random.seed(SETTINGS["seed"])
    device = "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"
    db = load_metadata(); assert_patient_disjoint(db)
    x_all = load_lo_all(db)
    findings = [(panel, mod, k) for panel, mod, _ in PANELS for k in mod.FINDINGS]
    Y_all = np.array([[{**rp.labels(c), **cp.labels(c), **sp.labels(c)}[k] for _, _, k in findings]
                      for c in db.scp_codes], dtype=np.float32)

    pos = {i: n for n, i in enumerate(db.index)}
    def part(folds):
        rows = db.index[db.strat_fold.isin(folds)].sort_values()
        idx = [pos[i] for i in rows]
        return rows, filter_ecg(np.asarray(x_all[idx]), FS_LO), Y_all[idx]

    _, x_learn, y_learn = part(LEARN_FOLDS)
    _, x_stop, y_stop = part((STOP_FOLD,))
    test_ids, x_test, y_test = part((VAL_FOLD,))
    mean, std = lead_stats(x_learn)                          # from training ECGs only
    x_learn, x_stop, x_test = (standardize(x, mean, std) for x in (x_learn, x_stop, x_test))
    print(f"learn: folds 1-7, {len(x_learn)} ECGs | stop: fold 8, {len(x_stop)} | test: fold 9, {len(x_test)} "
          f"| fold 10 not used | device: {device}")

    model = ECGResNet(len(findings), SETTINGS["dropout"]).to(device)
    print(f"parameters: {sum(p.numel() for p in model.parameters()):,}")
    opt = torch.optim.AdamW(model.parameters(), lr=SETTINGS["lr"], weight_decay=SETTINGS["weight_decay"])
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="max", factor=0.5, patience=2)
    out_dir = RESULTS_DIR / "cnn_fold9"; out_dir.mkdir(parents=True, exist_ok=True)
    best, best_epoch, log = -1.0, 0, []
    xt, yt = torch.from_numpy(x_learn).permute(0, 2, 1), torch.from_numpy(y_learn)
    for epoch in range(1, SETTINGS["max_epochs"] + 1):
        t0 = time.time(); model.train(); losses = []
        order = torch.randperm(len(xt))
        for i in range(0, len(xt), SETTINGS["batch"]):
            b = order[i:i + SETTINGS["batch"]]
            loss = masked_bce(model(xt[b].to(device)), yt[b].to(device))
            opt.zero_grad(); loss.backward(); opt.step(); losses.append(loss.item())
        stop_auc = macro_auroc(y_stop, predict(model, x_stop, device))
        sched.step(stop_auc)
        log.append({"epoch": epoch, "train_loss": np.mean(losses), "fold8_macro_auroc": stop_auc,
                    "lr": opt.param_groups[0]["lr"], "seconds": time.time() - t0})
        print(f"  epoch {epoch:2d}  loss {np.mean(losses):.4f}  fold-8 AUROC {stop_auc:.4f}  ({time.time() - t0:.0f}s)",
              flush=True)
        if stop_auc > best:
            best, best_epoch = stop_auc, epoch
            torch.save(model.state_dict(), out_dir / "cnn.pt")
        elif epoch - best_epoch >= SETTINGS["patience"]:
            print(f"  early stop: best fold-8 AUROC {best:.4f} at epoch {best_epoch}")
            break
    pd.DataFrame(log).to_csv(out_dir / "training_log.csv", index=False)

    model.load_state_dict(torch.load(out_dir / "cnn.pt", map_location=device))
    p_test = predict(model, x_test, device)
    xgb = pd.read_csv(RESULTS_DIR / "xgb_fold9" / "per_record.csv", index_col="ecg_id").loc[test_ids]
    rows, per = [], {"ecg_id": list(test_ids)}
    for j, (panel, mod, k) in enumerate(findings):
        tier = dict((p, t) for p, _, t in PANELS)[panel]
        jev = pd.read_csv(RESULTS_DIR / f"{tier}_fold9" / "per_record.csv", index_col="ecg_id").loc[test_ids]
        keep = ~np.isnan(y_test[:, j])
        y, pc = y_test[keep, j].astype(int), p_test[keep, j]
        pj, pb = jev[f"jev_{k}"].values[keep], xgb[f"boost_{k}"].values[keep]
        per[f"y_{k}"], per[f"cnn_{k}"] = y_test[:, j], p_test[:, j]
        c_lo, c_hi = auroc_ci(y, pc)
        dj, dx = paired_diff_ci(y, pc, pj), paired_diff_ci(y, pc, pb)
        rows.append({"type": panel, "finding": k, "name": mod.FINDINGS[k][1], "n_test_pos": int(y.sum()),
                     "cnn_auroc": roc_auc_score(y, pc), "cnn_lo": c_lo, "cnn_hi": c_hi,
                     "xgb_auroc": roc_auc_score(y, pb), "jev_auroc": roc_auc_score(y, pj),
                     "cnn_minus_jev_lo": dj[0], "cnn_minus_jev_hi": dj[1],
                     "cnn_minus_xgb_lo": dx[0], "cnn_minus_xgb_hi": dx[1]})
    t = pd.DataFrame(rows).set_index("finding")
    verdict = lambda lo, hi, a, b: np.where(lo > 0, a, np.where(hi < 0, b, "tie"))  # noqa: E731
    t["vs_jev"] = verdict(t.cnn_minus_jev_lo, t.cnn_minus_jev_hi, "CNN", "Jev")
    t["vs_xgb"] = verdict(t.cnn_minus_xgb_lo, t.cnn_minus_xgb_hi, "CNN", "XGBoost")
    t.to_csv(out_dir / "summary.csv"); pd.DataFrame(per).to_csv(out_dir / "per_record.csv", index=False)
    pd.set_option("display.width", 200); pd.set_option("display.precision", 3)
    print(f"\nbest epoch {best_epoch}, fold-8 macro AUROC {best:.4f}\n")
    print(t[["type", "n_test_pos", "jev_auroc", "xgb_auroc", "cnn_auroc", "vs_jev", "vs_xgb"]].to_string())
    print("\nmean AUROC by type:\n" + t.groupby("type", sort=False)[["jev_auroc", "xgb_auroc", "cnn_auroc"]].mean().to_string())

    fig, ax = plt.subplots(figsize=(8, 0.5 * len(t) + 1.2))
    names = list(t.index)[::-1]
    for i, k in enumerate(names):
        r = t.loc[k]
        for col, color, dy, lab in [("jev_auroc", BLUE, 0.2, "Jev (no ECG training)"),
                                    ("xgb_auroc", ORANGE, 0, "XGBoost (our measurements)"),
                                    ("cnn_auroc", YELLOW, -0.2, "CNN from scratch (raw signal)")]:
            ax.plot(r[col], i + dy, "o", ms=7, color=color, mec=SURFACE, mew=1.5, label=lab if i == 0 else None)
        ax.plot([r.cnn_lo, r.cnn_hi], [i - 0.2] * 2, color=YELLOW, lw=2)
        ax.text(max(r.jev_auroc, r.xgb_auroc, r.cnn_hi) + 0.005, i, f"{r.cnn_auroc:.3f}", va="center",
                fontsize=7, color=INK2)
    ax.set_yticks(range(len(names)), [f"{t.loc[k, 'name']} (n={int(t.loc[k, 'n_test_pos'])})" for k in names], fontsize=8)
    ax.set_xlabel("AUROC on fold 9 (CNN with 95% bootstrap CI), higher is better"); ax.grid(axis="y", visible=False)
    ax.legend(frameon=False, loc="lower left", fontsize=8)
    ax.set_title("Jev vs XGBoost vs CNN from scratch, PTB-XL fold 9", loc="left", fontsize=12, color=INK)
    fig.tight_layout(); fig.savefig(out_dir / "jev_xgb_cnn.png", dpi=160); plt.close(fig)
    print(f"\nsaved: {out_dir}")


if __name__ == "__main__":
    main()
