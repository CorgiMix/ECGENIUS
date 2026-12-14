"""Exploratory data analysis of PTB-XL for the 17 findings.

What it shows:
  0. A first look at the table: shape, column types, missing values, basic statistics.
  1. How many positive ECGs each finding has, in the training folds (1-8) and the check fold (9).
  2. Who the patients are (age, sex), per split.
  3. How many ECGs have a noise note from the PTB-XL annotators, per split.

Fold 10 is the sealed final test: only its size is reported, never its labels.
PTB-XL sets the age of patients over 89 to 300 (privacy); we show them as "90+".

Usage:  uv run python scripts/run_eda.py
Output: results/eda/ (CSV tables + 2 PNG charts)
"""

import logging
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from ecg_guardian import conduction_panel as cp, rhythm_panel as rp, structure_panel as sp  # noqa: E402
from ecg_guardian.config import RESULTS_DIR  # noqa: E402
from ecg_guardian.labels import TEST_FOLD, TRAIN_FOLDS, VAL_FOLD, assert_patient_disjoint, load_metadata  # noqa: E402
from ecg_guardian.report import BLUE, INK, INK2, ORANGE  # noqa: E402

logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)   # Windows font not on macOS
PANELS = [("rhythm", rp), ("conduction", cp), ("structure", sp)]
NOISE_COLS = ["baseline_drift", "static_noise", "burst_noise", "electrodes_problems"]


def split_name(fold: int) -> str:
    return "train (folds 1-8)" if fold in TRAIN_FOLDS else "check (fold 9)" if fold == VAL_FOLD else "final test (fold 10)"


def main():
    db = load_metadata()
    assert_patient_disjoint(db)
    db["split"] = db.strat_fold.map(split_name)
    out = RESULTS_DIR / "eda"; out.mkdir(parents=True, exist_ok=True)
    seen = db[db.strat_fold != TEST_FOLD]          # labels of fold 10 stay sealed

    # 0. First look at the table (metadata only, no diagnosis labels)
    raw = db.drop(columns="split")                 # the table as PTB-XL gives it
    print(f"Shape: {raw.shape[0]} ECGs x {raw.shape[1]} columns\n")
    overview = pd.DataFrame({"type": raw.dtypes.astype(str), "missing": raw.isna().sum(),
                             "missing_pct": (100 * raw.isna().mean()).round(1),
                             "unique": raw.drop(columns="scp_codes").nunique().reindex(raw.columns)})
    overview.to_csv(out / "columns.csv")
    print("Columns:\n" + overview.to_string() + "\n")
    print("Numbers (age 300 = over 89):\n" + db[["age", "height", "weight"]].describe().round(1).to_string() + "\n")
    print("Sex (0 = male, 1 = female):\n" + db.sex.value_counts().to_string() + "\n")
    print("Codes per ECG:\n" + db.scp_codes.apply(len).describe().round(2).to_string() + "\n")

    # 1. Size of each split
    sizes = db.groupby("split").agg(ecgs=("patient_id", "size"), patients=("patient_id", "nunique"))
    print("Splits:\n" + sizes.to_string() + "\n")

    # 2. Positives per finding (uncertain labels, likelihood < 50, counted apart)
    rows = []
    for panel, mod in PANELS:
        Y = pd.DataFrame([mod.labels(c) for c in seen.scp_codes], index=seen.index)
        for k in mod.FINDINGS:
            for split, idx in seen.groupby("split").groups.items():
                y = Y.loc[idx, k]
                rows.append({"type": panel, "finding": k, "name": mod.FINDINGS[k][1], "split": split,
                             "positives": int((y == 1).sum()), "uncertain": int(y.isna().sum()),
                             "percent": 100 * (y == 1).sum() / y.notna().sum()})
    counts = pd.DataFrame(rows)
    wide = counts.pivot_table(index=["type", "finding"], columns="split", values="positives", sort=False)
    unc = counts.groupby("finding", sort=False)["uncertain"].sum()
    wide["uncertain (left out)"] = unc.reindex(wide.index.get_level_values("finding")).values
    counts.to_csv(out / "findings_counts.csv", index=False)
    print("Positive ECGs per finding:\n" + wide.to_string() + "\n")

    # 3. Patients: age and sex (sex: 0 = male, 1 = female in PTB-XL)
    db["age90"] = db.age.clip(upper=90)
    people = db.groupby("split").agg(median_age=("age90", "median"),
                                     age_iqr=("age90", lambda a: f"{a.quantile(.25):.0f}-{a.quantile(.75):.0f}"),
                                     over_89=("age", lambda a: int((a > 89).sum())),
                                     female_pct=("sex", lambda s: round(100 * s.mean(), 1)))
    people.to_csv(out / "patients.csv")
    print("Patients:\n" + people.to_string() + "\n")

    # 4. Noise notes from the annotators
    noise = db.groupby("split")[NOISE_COLS].agg(lambda c: round(100 * c.notna().mean(), 1))
    noise["any_noise_pct"] = db.groupby("split")[NOISE_COLS].apply(lambda d: round(100 * d.notna().any(axis=1).mean(), 1))
    noise.to_csv(out / "noise.csv")
    print("ECGs with a noise note (%):\n" + noise.to_string() + "\n")

    # Chart 1: positives per finding, train vs check
    order = [k for _, mod in PANELS for k in mod.FINDINGS][::-1]
    names = {r.finding: f"{r.name} ({r.type})" for r in counts.itertuples()}
    fig, ax = plt.subplots(figsize=(8, 0.42 * len(order) + 1.2))
    y = np.arange(len(order))
    for split, color, dy in [("train (folds 1-8)", BLUE, 0.19), ("check (fold 9)", ORANGE, -0.19)]:
        v = counts[counts.split == split].set_index("finding").loc[order, "positives"]
        ax.barh(y + dy, v, height=0.36, color=color, label=split)
        for yi, n in zip(y, v):
            ax.text(n * 1.08, yi + dy, str(n), va="center", fontsize=7, color=INK2)
    ax.set_xscale("log"); ax.set_yticks(y, [names[k] for k in order], fontsize=8)
    ax.set_xlabel("Positive ECGs (log scale)"); ax.grid(axis="y", visible=False)
    ax.legend(frameon=False, loc="lower right", fontsize=8)
    ax.set_title("How many examples of each finding? PTB-XL", loc="left", fontsize=12, color=INK)
    fig.tight_layout(); fig.savefig(out / "eda_findings.png", dpi=160); plt.close(fig)

    # Chart 2: age by sex, all ECGs not in fold 10
    fig, ax = plt.subplots(figsize=(7, 3.6))
    bins = np.arange(0, 95, 5)
    for sex, color, lab in [(0, BLUE, "male"), (1, ORANGE, "female")]:
        ax.hist(seen.loc[seen.sex == sex, "age"].clip(upper=90), bins=bins, color=color, histtype="step",
                lw=2, label=lab)
    ax.set_xlabel("Age (90 = 90 or older)"); ax.set_ylabel("ECGs"); ax.legend(frameon=False)
    ax.set_title("Patient age by sex, folds 1-9", loc="left", fontsize=12, color=INK)
    fig.tight_layout(); fig.savefig(out / "eda_age_sex.png", dpi=160); plt.close(fig)
    print(f"saved: {out}")


if __name__ == "__main__":
    main()
