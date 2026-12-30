"""Sure / not sure: ECGFounder answers alone when it is sure, and sends the ECG to the cardiologist when not.

The cardiologist is simulated with PTB-XL's labels, so an ECG that is sent has no mistake.

  1. Head: one logistic regression per finding on ECGFounder's 1,024 numbers, trained on folds 1-7
     (C comes from results/ecgfounder_fold9/summary.csv, where it was chosen on fold 8).
  2. Answer: "present" when the probability reaches the threshold. Two rules are compared:
       fixed        0.5 for every finding
       per_finding  one threshold per finding: the highest one that finds --sens of the cases of fold 8
                    (never above 0.5). Without it, rare findings are "surely absent" and get missed.
  3. Sureness of an ECG = product over the 17 findings of the probability of the answer given
     (p if "present", 1 - p if "absent"): roughly the chance that all 17 answers are right.
     It treats the findings as independent; the calibration chart checks if the number can be trusted.
  4. Cut-off: chosen on fold 8, so that at most --target of the ECGs the AI answers alone contain a mistake.
  5. Score: fold 9, with thresholds and cut-off already fixed. Fold 10 is never read.

--sens 0.90 was chosen on fold 8: the lowest of 0.80, 0.85, 0.90, 0.95 for which no finding has more than 5%
of its cases missed by the AI (at --target 0.10).
Mistake = at least one of the 17 answers differs from PTB-XL. Uncertain labels are skipped.
95% CIs: 1,000 bootstrap resamples of the patients of fold 9 (thresholds and cut-off stay fixed).

Usage:  uv run python scripts/run_deferral.py [--target 0.10] [--sens 0.90]   (needs the cache of run_ecgfounder.py)
Output: results/deferral_fold9/
          summary.csv      share answered alone and mistakes, per rule and target
          per_finding.csv  threshold, calibration and missed cases of each finding
          by_group.csv     the same scores by sex and age
          calibration.csv, curve.csv, per_record.csv, deferral.png, calibration.png, per_finding.png
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_ecgfounder import SHORT, fit_head, plt  # noqa: E402
from ecg_guardian.agent.findings import KEYS, labels  # noqa: E402
from ecg_guardian.config import CACHE_DIR, RESULTS_DIR  # noqa: E402
from ecg_guardian.labels import assert_patient_disjoint, load_metadata  # noqa: E402

TARGETS = (0.05, 0.10, 0.15, 0.20)
N_BOOT = 1000
COLORS = {"fixed": "#898781", "per_finding": "#2a78d6"}
NAMES = {"fixed": "0.5 for every finding", "per_finding": "one threshold per finding"}


def choose_cutoff(sure: np.ndarray, wrong: np.ndarray, target: float) -> float:
    """Lowest cut-off such that the ECGs with sureness >= cut-off have an error rate <= target."""
    order = np.argsort(-sure, kind="stable")
    rate = np.cumsum(wrong[order]) / np.arange(1, len(order) + 1)
    ok = np.flatnonzero(rate <= target)
    return float(sure[order][ok[-1]]) if len(ok) else np.inf


def choose_thresholds(P: np.ndarray, Y: np.ndarray, sens: float) -> np.ndarray:
    """Per finding, the highest threshold (at most 0.5) that finds at least `sens` of the positive ECGs."""
    return np.array([min(0.5, np.quantile(P[Y[:, j] == 1, j], 1 - sens, method="lower")) for j in range(P.shape[1])])


def judge(P: np.ndarray, Y: np.ndarray, thr: np.ndarray) -> dict:
    """Sureness of each ECG, and which answers are missed cases or false alarms (uncertain labels: neither)."""
    says = P >= thr
    miss, false_alarm = (Y == 1) & ~says, (Y == 0) & says
    return {"sure": np.where(says, P, 1 - P).prod(1), "miss": miss, "false_alarm": false_alarm,
            "wrong": (miss | false_alarm).any(1)}


def patient_boots(patient: np.ndarray, n: int = N_BOOT, seed: int = 0) -> list[np.ndarray]:
    """Row numbers of n resamples: patients are drawn with replacement, with all their ECGs."""
    rng = np.random.default_rng(seed)
    _, inv = np.unique(patient, return_inverse=True)
    rows = np.split(np.argsort(inv, kind="stable"), np.cumsum(np.bincount(inv))[:-1])
    return [np.concatenate([rows[i] for i in rng.integers(0, len(rows), len(rows))]) for _ in range(n)]


def share(num: np.ndarray, den: np.ndarray, boots: list) -> tuple[float, float, float]:
    """num.sum() / den.sum() with its 95% CI."""
    if not den.any():
        return (np.nan,) * 3
    with np.errstate(invalid="ignore", divide="ignore"):
        b = [num[s].sum() / den[s].sum() for s in boots]
    return (num.sum() / den.sum(), *np.nanpercentile(b, [2.5, 97.5]))


def outcome(j: dict, cutoff: float, boots: list, keep=None) -> dict:
    """Scores of the triage, on all ECGs or on those of a group (keep)."""
    keep = np.ones(len(j["sure"]), bool) if keep is None else keep
    alone = keep & (j["sure"] >= cutoff)
    row = {"n_ecgs": int(keep.sum()), "n_alone": int(alone.sum()), "n_mistakes_alone": int((alone & j["wrong"]).sum())}
    for name, num, den in [("share_alone", alone, keep), ("mistake_rate_alone", alone & j["wrong"], alone),
                           ("missed_rate_alone", alone & j["miss"].any(1), alone),
                           ("mistake_rate_all", alone & j["wrong"], keep)]:
        row[name], row[f"{name}_lo"], row[f"{name}_hi"] = share(num, den, boots)
    return row


def calibration(p: np.ndarray, y: np.ndarray, bins: int = 10) -> pd.DataFrame:
    """Bins of equal size: mean probability announced against the share that is really true."""
    g = pd.qcut(p, bins, labels=False, duplicates="drop")
    return pd.DataFrame({"bin": g, "said": p, "true": y}).groupby("bin").agg(
        n=("said", "size"), said=("said", "mean"), true=("true", "mean")).reset_index()


def ece(p, y) -> float:
    """Expected calibration error: mean gap between announced and real, over the bins."""
    c = calibration(p, y)
    return float((c.n * (c.said - c.true).abs()).sum() / c.n.sum())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", type=float, default=0.10); ap.add_argument("--sens", type=float, default=0.90)
    args = ap.parse_args()
    db = load_metadata(); assert_patient_disjoint(db)
    db = db[db.strat_fold <= 9].sort_index()
    z = np.load(CACHE_DIR / "ecgfounder_folds1-9.npz")
    assert np.array_equal(z["ecg_id"], db.index.values)
    feat, fold = z["feat"], db.strat_fold.values
    Y = np.array([labels(c) for c in db.scp_codes])
    C = pd.read_csv(RESULTS_DIR / "ecgfounder_fold9" / "summary.csv", index_col="finding").head_C

    held = fold >= 8
    P = np.empty((held.sum(), len(KEYS)))
    for i, k in enumerate(KEYS):
        tr = (fold <= 7) & ~np.isnan(Y[:, i])
        P[:, i] = fit_head(feat[tr], Y[tr, i], C[k])(feat[held])
    v, t = fold[held] == 8, fold[held] == 9
    Pv, Yv, Pt, Yt, info = P[v], Y[held][v], P[t], Y[held][t], db[held][t]
    boots = patient_boots(info.patient_id.values)
    out = RESULTS_DIR / "deferral_fold9"; out.mkdir(parents=True, exist_ok=True)

    rules = {"fixed": np.full(len(KEYS), 0.5), "per_finding": choose_thresholds(Pv, Yv, args.sens)}
    J, cut, rows = {}, {}, []
    for rule, thr in rules.items():
        jv, J[rule] = judge(Pv, Yv, thr), judge(Pt, Yt, thr)
        for tg in sorted({*TARGETS, args.target}):
            c = choose_cutoff(jv["sure"], jv["wrong"], tg)
            if tg == args.target:
                cut[rule] = c
            rows.append({"rule": rule, "target": tg, "cutoff": c, **outcome(J[rule], c, boots)})
        rows.append({"rule": rule, "target": np.nan, "cutoff": -np.inf, **outcome(J[rule], -np.inf, boots)})
    res = pd.DataFrame(rows); res.to_csv(out / "summary.csv", index=False)

    # per finding: missed = share of ALL its cases that the AI kept and called absent (cases sent are not missed)
    per = []
    for i, k in enumerate(KEYS):
        known, pos = ~np.isnan(Yt[:, i]), Yt[:, i] == 1
        row = {"finding": k, "n_cases": int(pos.sum()), "mean_said": Pt[known, i].mean(), "really_true": Yt[known, i].mean(),
               "ece": ece(Pt[known, i], Yt[known, i]), "brier": np.mean((Pt[known, i] - Yt[known, i]) ** 2)}
        for rule in rules:
            alone, miss = J[rule]["sure"] >= cut[rule], J[rule]["miss"][:, i]
            row |= {f"{rule}_threshold": rules[rule][i], f"{rule}_cases_kept": int((alone & pos).sum()),
                    f"{rule}_missed": int((alone & miss).sum())}
            row[f"{rule}_missed_rate"], row[f"{rule}_missed_rate_lo"], row[f"{rule}_missed_rate_hi"] = share(alone & miss, pos, boots)
        per.append(row)
    per = pd.DataFrame(per).set_index("finding"); per.to_csv(out / "per_finding.csv")

    # by sex and age (PTB-XL writes 300 for patients over 89)
    groups = {"men": info.sex.values == 0, "women": info.sex.values == 1, "under 50": info.age.values < 50,
              "50-69": (info.age.values >= 50) & (info.age.values < 70), "70 and over": info.age.values >= 70}
    by = pd.DataFrame([{"rule": r, "group": g, **outcome(J[r], cut[r], boots, m)} for r in rules for g, m in groups.items()])
    by.to_csv(out / "by_group.csv", index=False)

    cal = pd.concat([calibration(J[r]["sure"], ~J[r]["wrong"]).assign(rule=r) for r in rules])
    cal.to_csv(out / "calibration.csv", index=False)
    curves = []
    for r in rules:
        order = np.argsort(-J[r]["sure"], kind="stable"); n = np.arange(1, len(order) + 1)
        curves.append(pd.DataFrame({"rule": r, "share_alone": n / len(n), "mistake_rate": np.cumsum(J[r]["wrong"][order]) / n,
                                    "missed_rate": np.cumsum(J[r]["miss"].any(1)[order]) / n}))
    curves = pd.concat(curves); curves.to_csv(out / "curve.csv", index=False)
    rec = pd.DataFrame(Pt, index=info.index, columns=[f"p_{k}" for k in KEYS])
    for n, r in enumerate(rules):
        rec.insert(2 * n, f"sure_{r}", J[r]["sure"]); rec.insert(2 * n + 1, f"wrong_{r}", J[r]["wrong"])
    rec.to_csv(out / "per_record.csv")

    charts(res, per, cal, curves, args.target, out)
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40)
    ci = lambda d, c: [f"{a:.1%} ({l:.1%}-{h:.1%})" for a, l, h in zip(d[c], d[f"{c}_lo"], d[f"{c}_hi"])]  # noqa: E731
    cols = ["share_alone", "mistake_rate_alone", "missed_rate_alone"]
    print(res[["rule", "target", "n_alone"]].assign(**{c: ci(res, c) for c in cols}).to_string(index=False))
    print(f"\nPer finding, target {args.target:.0%}:\n" + per[["n_cases", "ece", "per_finding_threshold"]].round(3).assign(
        **{f"missed_{r}": ci(per, f"{r}_missed_rate") for r in rules}).to_string())
    print("\nBy group:\n" + by[["rule", "group", "n_ecgs"]].assign(**{c: ci(by, c) for c in cols}).to_string(index=False))
    for r in rules:
        s, ok = J[r]["sure"], ~J[r]["wrong"]
        print(f"calibration of sureness, {r}: announced {s.mean():.3f}, real {ok.mean():.3f}, ECE {ece(s, ok):.3f}")
    print(f"saved: {out}")


def charts(res, per, cal, curves, target, out):
    def style(ax):
        ax.grid(alpha=.3); ax.spines[["top", "right"]].set_visible(False)

    fig, ax = plt.subplots(figsize=(8, 4.8))
    for r, d in curves.groupby("rule", sort=False):
        d = d.iloc[50:]; ax.plot(d.share_alone * 100, d.mistake_rate * 100, color=COLORS[r], lw=2, label=NAMES[r])
        q = res[(res.rule == r) & (res.target == target)].iloc[0]
        x, y = q.share_alone * 100, q.mistake_rate_alone * 100
        ax.errorbar(x, y, xerr=[[x - q.share_alone_lo * 100], [q.share_alone_hi * 100 - x]],
                    yerr=[[y - q.mistake_rate_alone_lo * 100], [q.mistake_rate_alone_hi * 100 - y]],
                    fmt="o", color=COLORS[r], ms=8, capsize=3)
    ax.axhline(target * 100, color="#eb6834", ls="--", lw=1, label=f"limit set on fold 8 ({target:.0%})")
    ax.set_xlabel("ECGs the AI answers alone (%)"); ax.set_ylabel("ECGs with a mistake, among those (%)")
    ax.set_title("The more ECGs the AI keeps, the more mistakes it makes (fold 9, 95% CI)", fontsize=11)
    ax.set_xlim(0, 100); ax.set_ylim(0); ax.legend(frameon=False, fontsize=9); style(ax)
    fig.savefig(out / "deferral.png", dpi=300, bbox_inches="tight"); plt.close(fig)

    fig, ax = plt.subplots(figsize=(5, 4.8))
    ax.plot([0, 100], [0, 100], color="#0b0b0b", ls="--", lw=1, label="perfect")
    for r, d in cal.groupby("rule", sort=False):
        ax.plot(d.said * 100, d.true * 100, "-o", ms=4, color=COLORS[r], label=NAMES[r])
    ax.set_xlabel("Sureness announced (%)"); ax.set_ylabel("ECGs with all 17 answers right (%)")
    ax.set_title("Can we trust the sureness? (fold 9)", fontsize=11)
    ax.set_xlim(0, 100); ax.set_ylim(0, 100); ax.legend(frameon=False, fontsize=9); style(ax)
    fig.savefig(out / "calibration.png", dpi=300, bbox_inches="tight"); plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 6)); y = np.arange(len(per))[::-1]
    for r, dy in (("fixed", .17), ("per_finding", -.17)):
        m = per[f"{r}_missed_rate"] * 100
        ax.errorbar(m, y + dy, xerr=[m - per[f"{r}_missed_rate_lo"] * 100, per[f"{r}_missed_rate_hi"] * 100 - m],
                    fmt="o", ms=5, capsize=2, color=COLORS[r], label=NAMES[r])
    ax.set_yticks(y, [f"{SHORT[k]} (n={n})" for k, n in per.n_cases.items()])
    ax.set_xlabel("Cases missed by the AI, among all cases of the finding (%, 95% CI)")
    ax.set_title(f"What the AI misses when it answers alone (fold 9, limit {target:.0%})", fontsize=11)
    ax.set_xlim(left=-.5); ax.legend(frameon=False, fontsize=9); style(ax)
    fig.savefig(out / "per_finding.png", dpi=300, bbox_inches="tight"); plt.close(fig)


if __name__ == "__main__":
    main()
