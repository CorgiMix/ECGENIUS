"""Agent with Gemini Helium as the mind: ECGFounder, then Gemini Decision 2 on text windows, then on the picture.

Compared with the simple rule (ask the cardiologist about every doubt) on the same random fold-9 ECGs as
run_agent.py eval. Same ECGFounder, same doubt cut-off and same safety rules (harness.py) for both.
The harness still checks the agent with XGBoost: a doubt cannot be closed against XGBoost's answer.
The cardiologist is simulated with PTB-XL's labels. Fold 10 is never read.

Each finished ECG is saved at once: a stopped run resumes without paying twice. --max-usd stops the run
when the estimated cost of this run reaches the limit.

Usage:  uv run --with "google-genai>=3.2" python scripts/run_helium.py --n 120 --max-usd 5
        (needs scripts/run_agent.py build, and the answers of scripts/run_gemini_image.py ask)
Output: results/helium/ (runs.jsonl with every step, per_ecg.csv, summary.csv)
"""

import argparse
import json
import sys
import threading
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

from run_agent import MEMORY, B, Data            # first: puts the project on the path
from ecg_guardian.agent.decision2 import TEXT_VERSION, Decision2
from ecg_guardian.agent.findings import KEYS
from ecg_guardian.agent.harness import run_with, simulated_cardiologist
from ecg_guardian.agent.memory import Memory
from ecg_guardian.agent.policies import HeliumPolicy, RulePolicy
from ecg_guardian.config import RESULTS_DIR

VERSION = f"helium-v1|{TEXT_VERSION}"                    # change it when the prompt or the tools change
USD_IN, USD_OUT, USD_DECISION = 1.50, 7.50, 0.10          # per million tokens, 28 Dec 2026; output includes thinking
OUT = RESULTS_DIR / "helium"
RUNS = OUT / "runs.jsonl"


def score(report: dict, y: np.ndarray) -> dict:
    """An ECG that is referred has no mistake: the cardiologist reads it."""
    wrong = ~np.isnan(y) & (np.isin(KEYS, report["present"]) != (y == 1)); alone = not report["refer"]
    return {"questions": report["questions"], "refer": report["refer"], "help": report["questions"] > 0 or report["refer"],
            "mistake": bool(wrong.any() and alone), "missed": bool((wrong & (y == 1)).any() and alone)}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--n", type=int, default=120); ap.add_argument("--max-usd", type=float, default=5.0)
    a = ap.parse_args()
    from google import genai
    client = genai.Client(http_options={"api_version": "v1beta"})
    d, brain, mem, reader = Data(), B.Brain.load(), Memory(MEMORY, read_only=True), Decision2(client)
    pool = d.db.index[d.fold == B.EXAM_FOLD]
    ids = [int(i) for i in np.random.default_rng(0).choice(pool, 120, replace=False)][:a.n] if a.n <= 120 else \
          [int(i) for i in np.random.default_rng(0).choice(pool, a.n, replace=False)]
    d.measures(ids[0]); F = d._m["9"]; OUT.mkdir(parents=True, exist_ok=True)
    tag = f"{VERSION}|brain{brain.version}"
    done = {r["ecg_id"]: r for r in map(json.loads, RUNS.read_text().splitlines()) if r["tag"] == tag} if RUNS.exists() else {}
    lock, spent, failed = threading.Lock(), [0.0], []

    def one(i):
        if spent[0] >= a.max_usd:
            return
        case, policy = d.case(i, brain, mem), HeliumPolicy(client)
        case.readers = {"read_text": lambda: reader.text(i, F[i]), "read_photo": lambda: reader.photo(i)}
        try:
            report = run_with(case, policy, simulated_cardiologist(d.Y[d.pos[i]]))
        except Exception as e:
            failed.append(f"{type(e).__name__}: {str(e)[:200]}"); report = None
        with lock:
            spent[0] += (policy.tokens[0] * USD_IN + policy.tokens[1] * USD_OUT) / 1e6
            if report:
                done[i] = {"tag": tag, "ecg_id": i, "tokens": policy.tokens, "tools": [e["tool"] for e in case.trace],
                           "report": report, "steps": case.trace}
                with RUNS.open("a") as f:
                    f.write(json.dumps(done[i]) + "\n")

    todo = [i for i in ids if i not in done]
    print(f"{len(ids)} ECGs, {len(ids) - len(todo)} already saved, {len(todo)} to run", flush=True)
    with ThreadPoolExecutor(24) as ex:
        list(ex.map(one, todo))

    ran, rows = [i for i in ids if i in done], []
    for i in ran:
        y = d.Y[d.pos[i]]
        rows.append({"policy": "helium", "ecg_id": i, **score(done[i]["report"], y)})
        rows.append({"policy": "rule", "ecg_id": i, **score(run_with(d.case(i, brain, mem), RulePolicy(), simulated_cardiologist(y)), y)})
    if not rows:
        sys.exit(f"nothing finished: {failed[:2]}")
    per = pd.DataFrame(rows); per.to_csv(OUT / "per_ecg.csv", index=False)
    cols = ["questions", "refer", "help", "mistake", "missed"]; w = per.pivot(index="ecg_id", columns="policy", values=cols).astype(float)
    rng = np.random.default_rng(0); boots = [rng.integers(0, len(w), len(w)) for _ in range(2000)]
    ci = lambda v: tuple(np.percentile([v[s].mean() for s in boots], [2.5, 97.5]))  # noqa: E731
    out = []
    for c in cols:
        h, r = w[c]["helium"].values, w[c]["rule"].values
        for name, v in (("helium", h), ("rule", r), ("helium - rule", h - r)):
            lo, hi = ci(v); out.append({"score": c, "policy": name, "mean": v.mean(), "lo": lo, "hi": hi})
    t = pd.DataFrame(out); t.to_csv(OUT / "summary.csv", index=False)
    print(t.round(3).to_string(index=False))
    tok = np.array([done[i]["tokens"] for i in ran]).mean(0); usd = (tok[0] * USD_IN + tok[1] * USD_OUT) / 1e6
    print(f"finished {len(ran)}/{len(ids)} | failed {len(failed)} {failed[:2]}\nHelium tokens per ECG: in {tok[0]:.0f}, out+thinking {tok[1]:.0f}"
          f" = ${usd:.4f} per ECG, ${usd * 2500:.0f} for 2,500 | this run ${spent[0] + reader.tokens * USD_DECISION / 1e6:.2f}")
    print("tools used (share of ECGs):", pd.Series([t for i in ran for t in set(done[i]["tools"])]).value_counts().div(len(ran)).round(2).to_dict())


if __name__ == "__main__":
    main()
