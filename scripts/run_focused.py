"""Run Decision 2 by its own rules on the unclear findings of the same fold 8 ECGs. Labels of fold 8 are never read.

Usage: .venv/Scripts/python.exe scripts/run_focused.py text --max-cost 0.12
       .venv/Scripts/python.exe scripts/run_focused.py zoom --max-cost 0.25
"""
import argparse
import json
import pickle
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from ecg_guardian import focused  # noqa: E402
from ecg_guardian.config import CACHE_DIR, RESULTS_DIR  # noqa: E402
from ecg_guardian.decision_tools import DecisionClient, draw_ecg  # noqa: E402
from ecg_guardian.labels import load_metadata  # noqa: E402
from ecg_guardian.signals import read_record  # noqa: E402

OUT = RESULTS_DIR / "decision_tools"


def draw(job):
    ecg_id, record, findings = job
    x = read_record(record)
    for f in findings:
        path = OUT / "zoom" / f"{ecg_id}_{f}.png"
        if not path.exists():
            path.write_bytes(draw_ecg(x, *focused.ZOOM[f][:2]))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("kind", choices=("text", "zoom")); ap.add_argument("--max-cost", type=float, required=True)
    a = ap.parse_args()
    past = pd.read_csv(OUT / "fold8_lookup.csv", index_col=0)
    unclear = json.loads((RESULTS_DIR / "triage/fold8.json").read_text())
    todo = [(int(i), f) for i in past.index for f in unclear[str(i)]]
    client = DecisionClient(OUT / f"answers_{a.kind}.jsonl", a.max_cost, workers=16)     # own file: both kinds can run at once

    def run(name, make, read):
        t, before = time.time(), client.cost
        table = pd.DataFrame([(i, f, read(ans)) for (i, f), ans in zip(todo, client.ask_all(make, todo))], columns=["ecg_id", "finding", "p"])
        table.pivot(index="ecg_id", columns="finding", values="p").to_csv(OUT / f"fold8_{name}.csv", float_format="%.6f")
        print(f"{name}: {len(todo)} questions in {time.time() - t:.0f} s, ${client.cost - before:.3f}", flush=True)

    if a.kind == "text":
        F = pickle.loads((CACHE_DIR / "features_agent1_fold8.pkl").read_bytes()); only = lambda ans: next(iter(ans.values()))
        run("focused", lambda k: focused.focused_request(F[k[0]], k[1]), only)
        run("focused_past", lambda k: focused.focused_request(F[k[0]], k[1], past.at[k]), only)
    else:
        t = time.time(); (OUT / "zoom").mkdir(parents=True, exist_ok=True); db = load_metadata()
        with ProcessPoolExecutor(5) as pool:
            list(pool.map(draw, [(int(i), db.at[i, "filename_hr"], unclear[str(i)]) for i in past.index], chunksize=8))
        print(f"drew {len(todo)} pictures in {time.time() - t:.0f} s", flush=True)
        run("zoom", lambda k: focused.zoom_request((OUT / "zoom" / f"{k[0]}_{k[1]}.png").read_bytes(), k[1]), focused.combine_checks)


if __name__ == "__main__":
    main()
