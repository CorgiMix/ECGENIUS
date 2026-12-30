"""Does the model improve when it learns from the cardiologist's answers, round after round?

The cardiologist is simulated with PTB-XL's labels. ECGFounder stays frozen; the head (one logistic
regression per finding) is retrained after each round.

  Start:   head trained on fold 1.
  Rounds:  folds 2, 3, 4, 5, 6, 7 arrive one at a time. The current model reads the new ECGs, keeps those it
           is sure about and sends the others to the cardiologist. It then learns from the answers.
  Cut-off: "sure" is set on fold 8 before each round (at most 10% of the kept ECGs with a mistake).
  Score:   fold 9 after each round. It is never used for learning. Fold 10 is never read.

Ways of learning (arms):
  sent        labels of the ECGs sent to the cardiologist
  sent_x3     same, and every answer the model got wrong counts 3 times
  sent_self   same as sent, plus the model's own answers on the ECGs it kept (self-training)
  random      labels of the same number of ECGs, picked at random (is asking when unsure a good choice?)
  all         labels of every ECG (upper reference: the cardiologist reads everything)

Limit: C was chosen on fold 8 by run_ecgfounder.py with a head trained on folds 1-7; it is the same for all arms.

Usage:  uv run python scripts/run_feedback.py      (needs the cache of run_ecgfounder.py)
Output: results/feedback_fold9/ (rounds.csv, final_vs_start.csv, chart)
"""

import os
import sys
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")      # one core per fit: the fits already run side by side
import numpy as np  # noqa: E402
import pandas as pd
from joblib import Parallel, delayed
from sklearn.linear_model import LogisticRegression
from scipy.stats import rankdata
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_deferral import choose_cutoff  # noqa: E402
from run_ecgfounder import PANELS, cp, plt, rp, sp  # noqa: E402
from ecg_guardian.config import CACHE_DIR, RESULTS_DIR  # noqa: E402
from ecg_guardian.labels import assert_patient_disjoint, load_metadata  # noqa: E402

TARGET, MISTAKE_WEIGHT, ROUNDS = 0.10, 3.0, (2, 3, 4, 5, 6, 7)
ARMS = {"sent": "ECGs sent to the cardiologist", "sent_x3": "same, mistakes count 3 times",
        "sent_self": "same + self-training", "random": "same number, random ECGs", "all": "every ECG"}


def fit_one(F, y, w, C, F_out):
    ok = ~np.isnan(y)
    s = StandardScaler().fit(F[ok])
    lr = LogisticRegression(C=C, max_iter=3000).fit(s.transform(F[ok]), y[ok], sample_weight=w[ok])
    return lr.predict_proba(s.transform(F_out))[:, 1]


def auroc(y, p):
    """Same value as sklearn's roc_auc_score (ties included), faster for the bootstrap."""
    pos = y == 1; n1 = pos.sum(); n0 = len(y) - n1
    return (rankdata(p)[pos].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def judge(P, Y):
    """Sureness and mistake flag of each ECG."""
    return np.maximum(P, 1 - P).prod(1), (~np.isnan(Y) & ((P > 0.5) != (Y == 1))).any(1)


def main():
    db = load_metadata(); assert_patient_disjoint(db)
    db = db[db.strat_fold <= 9].sort_index()
    z = np.load(CACHE_DIR / "ecgfounder_folds1-9.npz")
    assert np.array_equal(z["ecg_id"], db.index.values)
    feat, fold = z["feat"], db.strat_fold.values
    keys = [k for _, mod, _ in PANELS for k in mod.FINDINGS]
    Y = np.array([[{**rp.labels(c), **cp.labels(c), **sp.labels(c)}[k] for k in keys] for c in db.scp_codes], float)
    C = pd.read_csv(RESULTS_DIR / "ecgfounder_fold9" / "summary.csv", index_col="finding").head_C
    v, t = fold == 8, fold == 9
    rows, final, n_sent = [], {}, {}

    with Parallel(n_jobs=6, prefer="threads") as pool:
        for arm in ARMS:
            rng = np.random.default_rng(0)
            idx, T, W = np.flatnonzero(fold == 1), Y[fold == 1], np.ones((np.sum(fold == 1), len(keys)))
            asked = 0
            for r in range(len(ROUNDS) + 1):
                if r == 0 and final:                    # every arm starts from the same model
                    P = start
                else:
                    F_in, P = feat[idx], np.full((len(feat), len(keys)), np.nan)
                    need = fold >= 8 if r == len(ROUNDS) else (fold >= 8) | (fold == ROUNDS[r])
                    P[need] = np.column_stack(pool(delayed(fit_one)(F_in, T[:, j], W[:, j], C[k], feat[need])
                                                   for j, k in enumerate(keys)))
                if r == 0:
                    start = P
                cut = choose_cutoff(*judge(P[v], Y[v]), TARGET)
                sure, wrong = judge(P[t], Y[t]); alone = sure >= cut
                auc = np.mean([auroc(Y[t][m, j], P[t][m, j]) for j in range(len(keys))
                               for m in [~np.isnan(Y[t][:, j])]])
                rows.append({"arm": arm, "round": r, "n_asked": asked, "mean_auroc": auc, "mistake_rate_all": wrong.mean(),
                             "share_alone": alone.mean(), "mistake_rate_alone": wrong[alone].mean()})
                final[arm, r] = P[t]
                if r == len(ROUNDS):
                    break
                new = np.flatnonzero(fold == ROUNDS[r])
                send = judge(P[new], Y[new])[0] < cut
                if arm == "sent":
                    n_sent[r] = int(send.sum())
                if arm == "all":
                    send[:] = True
                elif arm == "random":
                    send = np.isin(new, rng.choice(new, n_sent[r], replace=False))
                got = new[send]; asked += len(got)
                w = np.where((P[got] > 0.5) != (Y[got] == 1), MISTAKE_WEIGHT if arm == "sent_x3" else 1.0, 1.0)
                idx, T, W = np.r_[idx, got], np.vstack([T, Y[got]]), np.vstack([W, w])
                if arm == "sent_self":
                    kept = new[~send]
                    idx, T = np.r_[idx, kept], np.vstack([T, (P[kept] > 0.5).astype(float)])
                    W = np.vstack([W, np.ones((len(kept), len(keys)))])
            print(f"  done: {arm}", flush=True)

    out = RESULTS_DIR / "feedback_fold9"; out.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows); df.to_csv(out / "rounds.csv", index=False)

    # paired bootstrap on fold 9: AUROC and mistake rate, last round against a reference
    last, n, rng = len(ROUNDS), int(t.sum()), np.random.default_rng(0)
    samples = [rng.integers(0, n, n) for _ in range(500)]
    def stats(P, s):
        y, p = Y[t][s], P[s]
        a = np.mean([auroc(y[m, j], p[m, j]) for j in range(len(keys)) for m in [~np.isnan(y[:, j])]])
        return np.array([a, judge(p, y)[1].mean()])
    refs = [("sent", ("sent", 0)), ("sent_x3", ("sent", last)), ("sent_self", ("sent", last)),
            ("random", ("sent", last)), ("all", ("sent", last))]
    used = {("sent", 0)} | {(a, last) for a in ARMS}
    boot = {m: np.array([stats(final[m], s) for s in samples]) for m in used}
    comp = []
    for arm, ref in refs:
        d = boot[arm, last] - boot[ref]
        lo, hi = np.percentile(d, [2.5, 97.5], axis=0); e = stats(final[arm, last], slice(None)) - stats(final[ref], slice(None))
        comp.append({"arm": arm, "minus": f"{ref[0]} round {ref[1]}", "auroc_diff": e[0], "auroc_lo": lo[0], "auroc_hi": hi[0],
                     "mistake_diff": e[1], "mistake_lo": lo[1], "mistake_hi": hi[1]})
    comp = pd.DataFrame(comp); comp.to_csv(out / "final_vs_start.csv", index=False)

    colors = dict(zip(ARMS, ["#2a78d6", "#eb6834", "#1baf7a", "#898781", "#0b0b0b"]))
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
    for ax, col, title, m in [(axes[0], "mean_auroc", "Score on fold 9 (mean AUROC, higher is better)", 1),
                              (axes[1], "mistake_rate_all", "ECGs with a mistake, no triage (%, lower is better)", 100)]:
        for arm, name in ARMS.items():
            d = df[df.arm == arm]; ax.plot(d["round"], d[col] * m, "-o", ms=4, color=colors[arm], label=name)
        ax.set_title(title, fontsize=11); ax.set_xlabel("Round of feedback"); ax.grid(alpha=.3)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].legend(frameon=False, fontsize=9, title="The model learns from")
    fig.tight_layout(); fig.savefig(out / "feedback.png", dpi=160); plt.close(fig)
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 20)
    print(df.round(4).to_string(index=False)); print(comp.round(4).to_string(index=False)); print(f"saved: {out}")


if __name__ == "__main__":
    main()
