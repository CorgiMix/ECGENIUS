"""Decision 2 on every unclear fold 8 question for the diseases where ECGFounder is weakest. No labels are read here.

Usage: .venv/Scripts/python.exe scripts/run_hard.py text --max-cost 0.45      (cases, focused_past, similar)
       .venv/Scripts/python.exe scripts/run_hard.py images --max-cost 0.55    (picture, zoom)
Output: results/decision_tools/hard_<version>.csv      Answers already paid for are reused.
"""
import argparse
import json
import pickle
import shutil
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent)); sys.path.insert(0, str(Path(__file__).resolve().parent))
from ecg_guardian import decision_tools as dt, doctor, focused  # noqa: E402
from ecg_guardian.agent_findings import FINDINGS, label  # noqa: E402
from ecg_guardian.config import CACHE_DIR, RESULTS_DIR  # noqa: E402
from ecg_guardian.labels import load_metadata  # noqa: E402
from ecg_guardian.signals import read_record  # noqa: E402
from precompute import measure  # noqa: E402

HARD = ("lvh", "asmi", "isch", "lafb", "pac", "ami", "imi", "std")     # ECGFounder AUROC 0.64-0.76 on unclear fold 8 cases
OUT = RESULTS_DIR / "decision_tools"


def draw(job):
    i, record, findings = job
    todo = [(OUT / "pictures" / f"{i}.png", ())] + [(OUT / "zoom" / f"{i}_{f}.png", focused.ZOOM[f][:2]) for f in findings]
    todo = [(p, a) for p, a in todo if not p.exists()]
    if todo:
        x = read_record(record)
        for path, a in todo:
            path.write_bytes(dt.draw_ecg(x, *a))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("kind", choices=("text", "images")); ap.add_argument("--max-cost", type=float, required=True)
    a = ap.parse_args(); t0 = time.time(); db = load_metadata()
    unclear = {int(i): [f for f in fs if f in HARD] for i, fs in json.loads((RESULTS_DIR / "triage/fold8.json").read_text()).items()}
    unclear = {i: fs for i, fs in unclear.items() if fs}; ids = sorted(unclear); pairs = [(i, f) for i in ids for f in unclear[i]]
    say = lambda s: print(f"[{a.kind} {time.time() - t0:4.0f} s] {s}", flush=True)
    say(f"{len(ids)} ECGs, {len(pairs)} questions")
    spent = [0.0]

    def ask(cache, make, items):
        c = dt.DecisionClient(OUT / cache, a.max_cost - spent[0], workers=16); ans = c.ask_all(make, items); spent[0] += c.cost
        return ans

    def save(name, table):          # table: {(ecg_id, finding): probability}
        pd.Series(table).unstack().rename_axis("ecg_id").to_csv(OUT / f"hard_{name}.csv", float_format="%.6f"); say(f"{name} done, ${spent[0]:.3f} so far")

    if a.kind == "text":
        with ProcessPoolExecutor(4) as pool:
            M = dict(zip(ids, pool.map(measure, [db.loc[i] for i in ids], chunksize=20)))
        past = {}
        for k in range(1, 8):
            past |= pickle.loads((CACHE_DIR / f"features_agent1_fold{k}.pkl").read_bytes())
        codes = db.loc[list(past), "scp_codes"]
        memory = doctor.Memory(list(past.values()), {f: np.array([label(c, f) for c in codes]) for f in FINDINGS})
        F = pickle.loads((CACHE_DIR / "features_agent1_fold8.pkl").read_bytes()); found = {i: memory.look_up(F[i]) for i in ids}
        share = {(i, f): round((found[i][f][0] + found[i][f][1]) / (doctor.K + 1), 6) for i, f in pairs}; save("similar", share)
        ans = dict(zip(ids, ask("answers.jsonl", lambda i: doctor.request(M[i], found[i]), ids))); save("cases", {(i, f): ans[i][f] for i, f in pairs})
        ans = ask("answers_text.jsonl", lambda k: focused.focused_request(F[k[0]], k[1], share[k]), pairs)
        save("focused_past", {k: v[k[1]] for k, v in zip(pairs, ans)})
    else:
        for d in ("pictures", "zoom"):
            (OUT / d).mkdir(parents=True, exist_ok=True)
        if not (OUT / "answers_picture.jsonl").exists():            # own file, so both kinds can run at once
            shutil.copy(OUT / "answers.jsonl", OUT / "answers_picture.jsonl")
        with ProcessPoolExecutor(5) as pool:
            list(pool.map(draw, [(i, db.at[i, "filename_hr"], unclear[i]) for i in ids], chunksize=8))
        say("pictures drawn")
        ans = dict(zip(ids, ask("answers_picture.jsonl", lambda i: dt.picture_request((OUT / "pictures" / f"{i}.png").read_bytes()), ids)))
        save("picture", {(i, f): ans[i][f] for i, f in pairs})
        ans = ask("answers_zoom.jsonl", lambda k: focused.zoom_request((OUT / "zoom" / f"{k[0]}_{k[1]}.png").read_bytes(), k[1]), pairs)
        save("zoom", {k: focused.combine_checks(v) for k, v in zip(pairs, ans)})


if __name__ == "__main__":
    main()
