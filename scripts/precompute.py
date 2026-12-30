"""Prepare the numbers Hermes is allowed to see. Runs in the project .venv, before Hermes.

For each ECG: measurements + ECGFounder probabilities + Gemini Decision probabilities -> one JSON cache.
The cache never contains the cardiologists' answers.

  uv run python scripts/precompute.py --check              one real ECG, to test the Gemini key
  uv run python scripts/precompute.py --fold 8 --dry-run   learning batch  (10 with, 10 without, for each of the 17 findings)
  uv run python scripts/precompute.py --fold 9 --dry-run   check sample    (50 with, 100 without; fewer if the fold has fewer)

ECGFounder: put its probabilities in data/ecgfounder_probs.csv with the column ecg_id and
one column per finding (the 17 names in ecg_guardian/agent_findings.py).
Without that file every ecgfounder_prob is a PLACEHOLDER (0.5) and --dry-run is required.
"""
import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from ecg_guardian import decision, structure_panel  # noqa: E402
from ecg_guardian.agent_findings import FINDINGS, MEASUREMENTS, label  # noqa: E402
from ecg_guardian.config import PROJECT_DIR, RESULTS_DIR  # noqa: E402
from ecg_guardian.features import (early_beat_shape, p_wave_consistency, r_peaks,  # noqa: E402
                                   rhythm_window_features, underlying_rhythm_cv)
from ecg_guardian.labels import load_metadata  # noqa: E402
from ecg_guardian.morphology import lead_measures, morphology  # noqa: E402
from ecg_guardian.signals import read_record  # noqa: E402

SIZES = {8: (10, 10), 9: (50, 100), 10: (50, 100)}
ECGFOUNDER_CSV = PROJECT_DIR / "data" / "ecgfounder_probs.csv"
NOT_MEASURABLE = "not measurable"


def draw_sample(rows: pd.DataFrame, finding: str, n_pos: int, n_neg: int, seed: int) -> list[int]:
    y = rows["scp_codes"].apply(lambda c: label(c, finding))
    rng = np.random.default_rng([seed, FINDINGS.index(finding)])
    pos, neg = rows.index[y == 1].to_numpy(), rows.index[y == 0].to_numpy()
    if len(pos) < n_pos or len(neg) < n_neg:
        print(f"Note: {finding} has only {len(pos)} with and {len(neg)} without in this fold; using what there is")
        n_pos, n_neg = min(n_pos, len(pos)), min(n_neg, len(neg))
    ids = np.concatenate([rng.choice(pos, n_pos, replace=False), rng.choice(neg, n_neg, replace=False)])
    return [int(i) for i in rng.permutation(ids)]


def clean(v, digits: int):
    return NOT_MEASURABLE if v is None or not math.isfinite(v) else round(float(v), digits)


def measure(row) -> dict:
    x = read_record(row.filename_hr)
    peaks = r_peaks(read_record(row.filename_lr), x)          # beat times in 500 Hz samples
    rhythm, leads = rhythm_window_features(peaks, 0, 10), lead_measures(x, peaks)
    n_early, early_sim = early_beat_shape(x, peaks)
    raw = {**rhythm, **morphology(x, peaks), **({} if leads is None else structure_panel.numbers(leads)),
           "n_early": n_early, "early_sim": early_sim, "p_cons": p_wave_consistency(x, peaks),
           "underlying_cv": underlying_rhythm_cv(peaks)}
    raw["st_mv"] = raw.get("st_min")          # lowest ST level without aVR
    return {k: clean(raw.get(k), digits) for k, (_, digits) in MEASUREMENTS.items()}


def load_ecgfounder() -> pd.DataFrame | None:
    if not ECGFOUNDER_CSV.exists():
        return None
    t = pd.read_csv(ECGFOUNDER_CSV)
    missing = {"ecg_id", *FINDINGS} - set(t.columns)
    if missing:
        sys.exit(f"data/ecgfounder_probs.csv: missing columns {sorted(missing)}")
    t = t.set_index("ecg_id")[list(FINDINGS)].astype(float)
    if not t.index.is_unique or not ((t >= 0) & (t <= 1)).all().all():
        sys.exit("data/ecgfounder_probs.csv: every ecg_id once, every probability from 0 to 1")
    return t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true", help="one real ECG only")
    ap.add_argument("--fold", type=int, choices=(8, 9, 10))
    ap.add_argument("--final", action="store_true", help="allow fold 10, once, at the very end")
    ap.add_argument("--dry-run", action="store_true", help="allow placeholder ECGFounder values")
    ap.add_argument("--pos", type=int)
    ap.add_argument("--neg", type=int)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    if not a.check and a.fold is None:
        ap.error("give --check or --fold")
    if a.fold == 10 and not a.final:
        sys.exit("Fold 10 is the final test. It needs --final, once, at the very end.")

    db = load_metadata()
    founder = load_ecgfounder()
    if a.check:
        rows = db[db.strat_fold == 8].sort_index()
        print("Reading one real ECG and asking", decision.MODEL, "...")
        eid = int(rows.index[0])
        m = measure(rows.loc[eid])
        print(f"ECG {eid} measurements:", json.dumps(m))
        print("Gemini Decision:", json.dumps(decision.ask(m, None, RESULTS_DIR / "dry_run" / "decisions.jsonl")))
        print("\nOK: the Gemini key and the real ECG data both work.")
        return

    if founder is None and not a.dry_run:
        sys.exit("data/ecgfounder_probs.csv is missing. Add --dry-run to test with PLACEHOLDER values.")
    if founder is not None and a.dry_run:
        print("Note: real ECGFounder values found; --dry-run only changes the output folder.")
    out = RESULTS_DIR / ("dry_run" if a.dry_run else "hermes")
    out.mkdir(parents=True, exist_ok=True)
    n_pos, n_neg = a.pos or SIZES[a.fold][0], a.neg or SIZES[a.fold][1]
    rows = db[db.strat_fold == a.fold].sort_index()

    sample = {}
    for f in FINDINGS:                      # drawn once, then reused
        path = out / f"fold{a.fold}_sample_{f}.json"
        if path.exists():
            sample[f] = json.loads(path.read_text(encoding="utf-8"))
        else:
            sample[f] = draw_sample(rows, f, n_pos, n_neg, a.seed)
            path.write_text(json.dumps(sample[f]), encoding="utf-8")
    ids = sorted(set().union(*sample.values()))
    if not set(ids) <= set(rows.index):
        sys.exit("A saved sample contains ECGs from another fold. Delete the sample files and run again.")
    if founder is not None and not set(ids) <= set(founder.index):
        sys.exit(f"ecgfounder_probs.csv has no values for {len(set(ids) - set(founder.index))} of the {len(ids)} ECGs")

    entries = []
    for n, eid in enumerate(ids, 1):
        m = measure(rows.loc[eid])
        ef = None if founder is None else founder.loc[eid].to_dict()
        d = decision.ask(m, ef, out / "decisions.jsonl")
        for f in FINDINGS:
            entries.append({"ecg_id": eid, "finding": f,
                            "ecgfounder_prob": 0.5 if ef is None else ef[f],     # PLACEHOLDER when ef is None
                            "ecgfounder_is_placeholder": ef is None,
                            "decide_prob": d[f], "decision_model": decision.MODEL, **m})
        if n % 10 == 0 or n == len(ids):
            print(f"{n}/{len(ids)} ECGs")
    path = out / f"cache_fold{a.fold}.json"
    path.write_text(json.dumps(entries), encoding="utf-8")
    print("Saved", path, "(PLACEHOLDER ECGFounder values: do not report)" if founder is None else "")


if __name__ == "__main__":
    try:
        main()
    except decision.DecisionError as e:
        sys.exit(f"\nPROBLEM: {e}")
