"""Run the three number-based versions of Decision 2 on the same unclear fold 8 ECGs as scripts/run_tools.py.

The memory holds folds 1-7 only (no patient is in two folds). Labels of fold 8 are never read here.
Usage: .venv/Scripts/python.exe scripts/run_doctor.py --max-cost 0.45
Output: results/decision_tools/fold8_{numbers,guide,cases,lookup}.csv   (lookup = the memory's own share, no AI)
"""
import argparse
import pickle
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent)); sys.path.insert(0, str(Path(__file__).resolve().parent))
from ecg_guardian import decision, doctor  # noqa: E402
from ecg_guardian.agent_findings import FINDINGS, label  # noqa: E402
from ecg_guardian.config import CACHE_DIR, RESULTS_DIR  # noqa: E402
from ecg_guardian.decision_tools import DecisionClient  # noqa: E402
from ecg_guardian.labels import load_metadata  # noqa: E402
from precompute import measure  # noqa: E402


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--max-cost", type=float, required=True, help="US dollars")
    a = ap.parse_args()
    out = RESULTS_DIR / "decision_tools"; db = load_metadata()
    ids = [int(i) for i in pd.read_csv(out / "fold8_windows.csv", index_col=0).index]
    t = time.time()
    with ProcessPoolExecutor(6) as pool:
        M = dict(zip(ids, pool.map(measure, [db.loc[i] for i in ids], chunksize=10)))
    past = {}
    for k in range(1, 8):
        past |= pickle.loads((CACHE_DIR / f"features_agent1_fold{k}.pkl").read_bytes())
    codes = db.loc[list(past), "scp_codes"]
    memory = doctor.Memory(list(past.values()), {f: np.array([label(c, f) for c in codes]) for f in FINDINGS})
    F = pickle.loads((CACHE_DIR / "features_agent1_fold8.pkl").read_bytes())
    found = {i: memory.look_up(F[i]) for i in ids}
    save = lambda name, rows: pd.DataFrame(rows, index=pd.Index(ids, name="ecg_id")).to_csv(out / f"fold8_{name}.csv", float_format="%.6f")
    save("lookup", [{f: (n + share) / (doctor.K + 1) for f, (n, share) in found[i].items()} for i in ids])
    print(f"measured {len(ids)} ECGs, searched {len(past)} past ones: {time.time() - t:.0f} s", flush=True)

    client = DecisionClient(out / "answers.jsonl", a.max_cost)
    for name, make in (("numbers", lambda i: decision.build_body(M[i], None)), ("guide", lambda i: doctor.request(M[i])),
                       ("cases", lambda i: doctor.request(M[i], found[i]))):
        t, before = time.time(), client.cost
        save(name, client.ask_all(make, ids))
        print(f"{name}: {time.time() - t:.0f} s, ${client.cost - before:.3f}", flush=True)


if __name__ == "__main__":
    main()
