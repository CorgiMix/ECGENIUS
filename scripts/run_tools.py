"""Run the two Decision 2 tools (sliding windows, picture) on ECGs the simple rule left unclear.

Sends measurements in words and drawn ECGs to Google (public PTB-XL data, no patient details). No labels are read.

Usage: .venv/Scripts/python.exe scripts/run_tools.py --fold 8 --n 400 --max-cost 0.50
Output: results/decision_tools/fold<N>_windows.csv and fold<N>_picture.csv (one probability per finding)
"""
import argparse
import json
import pickle
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from ecg_guardian import decision_tools as dt  # noqa: E402
from ecg_guardian.config import CACHE_DIR, RESULTS_DIR  # noqa: E402
from ecg_guardian.labels import load_metadata  # noqa: E402
from ecg_guardian.signals import read_record  # noqa: E402

OUT = RESULTS_DIR / "decision_tools"


def draw_to_file(job: tuple[int, str]) -> None:
    ecg_id, record = job
    path = OUT / "pictures" / f"{ecg_id}.png"
    if not path.exists():
        path.write_bytes(dt.draw_ecg(read_record(record)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fold", type=int, choices=(8, 9), required=True)
    ap.add_argument("--n", type=int, required=True, help="how many unclear ECGs, drawn at random")
    ap.add_argument("--max-cost", type=float, required=True, help="US dollars")
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()

    unclear = [int(e) for e, f in json.loads((RESULTS_DIR / "triage" / f"fold{a.fold}.json").read_text()).items() if f]
    ids = [int(i) for i in np.random.default_rng(a.seed).permutation(unclear)[:a.n]]       # a larger --n keeps these first
    F = pickle.loads((CACHE_DIR / f"features_agent1_fold{a.fold}.pkl").read_bytes())       # written by run_xgboost_agent.py
    db = load_metadata()
    client = dt.DecisionClient(OUT / "answers.jsonl", a.max_cost)

    def save(tool, answers):
        pd.DataFrame(answers, index=pd.Index(ids, name="ecg_id")).to_csv(OUT / f"fold{a.fold}_{tool}.csv", float_format="%.6f")
        print(f"{tool}: {len(ids)} ECGs in {time.time() - t:.0f} s, ${client.cost:.3f} so far, "
              f"median answer {np.median(client.seconds) if client.seconds else 0:.2f} s", flush=True)

    t = time.time()
    save("windows", client.ask_all(lambda i: dt.windows_request(F[i]), ids))
    t = time.time()
    (OUT / "pictures").mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(4) as pool:
        list(pool.map(draw_to_file, [(i, db.at[i, "filename_hr"]) for i in ids], chunksize=10))
    print(f"drew the pictures in {time.time() - t:.0f} s", flush=True)
    client.seconds.clear(); t = time.time()
    save("picture", client.ask_all(lambda i: dt.picture_request((OUT / "pictures" / f"{i}.png").read_bytes()), ids))


if __name__ == "__main__":
    main()
