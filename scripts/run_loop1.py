"""Loop 1 on a few unclear fold 8 ECGs: Hermes writes, code + Decision 2 check, Hermes fixes once, then planted errors test the checker.

No label is read. Usage: .venv/Scripts/python.exe scripts/run_loop1.py --n 10 --max-cost 0.30
Output: results/loops/notes.jsonl, planted.csv
"""
import argparse
import json
import pickle
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from ecg_guardian import doctor, explain as ex, rules  # noqa: E402
from ecg_guardian.agent_findings import FINDINGS, label  # noqa: E402
from ecg_guardian.config import CACHE_DIR, RESULTS_DIR  # noqa: E402
from ecg_guardian.decision_tools import DecisionClient  # noqa: E402
from ecg_guardian.hermes import Hermes  # noqa: E402
from ecg_guardian.labels import load_metadata  # noqa: E402

OUT = RESULTS_DIR / "loops"; LIMIT = 0.5                  # a check fails when Decision 2 says 50% or more; fixed before the first run


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--n", type=int, default=10); ap.add_argument("--max-cost", type=float, required=True); a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True); t0 = time.time(); d = rules.load_cases().drop(columns="y"); db = load_metadata()
    ids = [int(i) for i in np.random.default_rng(42).permutation(np.unique(d.ecg_id))[:a.n]]
    F = pickle.loads((CACHE_DIR / "features_agent1_fold8.pkl").read_bytes()); past = {}
    for k in range(1, 8):
        past |= pickle.loads((CACHE_DIR / f"features_agent1_fold{k}.pkl").read_bytes())
    memory = doctor.Memory(list(past.values()), {f: np.array([label(c, f) for c in db.loc[list(past), "scp_codes"]]) for f in FINDINGS})
    cases = {}
    for i in ids:
        similar = memory.look_up(F[i])
        cases[i] = {r.finding: (r.prob, ex.evidence(F[i], r.finding, r.prob, similar[r.finding][0])) for r in d[d.ecg_id == i].itertuples()}
    d2 = DecisionClient(OUT / "decision_answers.jsonl", 0.05); print(f"{len(ids)} ECGs, {sum(map(len, cases.values()))} findings, ready in {time.time() - t0:.0f} s", flush=True)

    def problems(text, case):
        try:
            notes = ex.parse(text, list(case))
        except ValueError as e:
            return None, {"answer": [str(e)]}, {}
        found, judged = {}, {}
        for f, (_, facts) in case.items():
            judged[f] = d2.ask(ex.check_request(notes[f], facts))
            bad = ex.check_numbers(notes[f], facts, f) + [ex.QUESTIONS[k][3] for k, p in judged[f].items() if p >= LIMIT]
            if bad:
                found[f] = bad
        return notes, found, judged

    def work(part):
        h, rows = Hermes(OUT / f"worker_loop1_{part[0]}.log"), []
        try:
            for i in part:
                if h.total >= a.max_cost / 3:
                    print("cost limit reached"); break
                case, t = cases[i], time.time(); text = h.ask(str(i), "\n\n".join(e for _, e in case.values()), system=ex.SYSTEM)
                notes, found, judged = problems(text, case); first = {"notes": notes, "problems": found, "checks": judged}
                if found:
                    listed = "\n".join(f"- {f}: {'; '.join(b)}" for f, b in found.items())
                    text = h.ask(str(i), f"A checker found possible problems:\n{listed}\nCompare each one with the evidence. Fix what is wrong, keep what is right, and send the complete JSON again.")
                    notes, found, judged = problems(text, case)
                rows.append({"ecg_id": i, "evidence": {f: e for f, (_, e) in case.items()}, "prob": {f: p for f, (p, _) in case.items()}, "first": first, "notes": notes,
                             "warnings": found, "checks": judged, "cost_usd": h.cost[str(i)], "tokens": h.tokens, "seconds": round(time.time() - t, 1)})
                print(f"ECG {i}: first try {sum(map(len, first['problems'].values()))} problems, after fixing {sum(map(len, found.values()))}, {rows[-1]['seconds']} s, ${h.cost[str(i)]:.4f}", flush=True)
        finally:
            h.close()
        return rows

    with ThreadPoolExecutor(3) as pool:
        rows = [r for part in pool.map(work, [ids[k::3] for k in range(3)]) for r in part]
    (OUT / "notes.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

    planted, n = [], 0                              # the checker is tested on the notes it had no complaint about, plus broken copies of them
    for r in rows:
        for f, note in (r["notes"] or {}).items():
            if f in r["warnings"]:
                continue
            for kind in ("none", *ex.QUESTIONS):
                bad = note if kind == "none" else ex.plant(note, kind, r["prob"][f], n)
                planted.append({"ecg_id": r["ecg_id"], "finding": f, "planted": kind, **d2.ask(ex.check_request(bad, r["evidence"][f]))})
            n += 1
    p = pd.DataFrame(planted); p.to_csv(OUT / "planted.csv", index=False, float_format="%.4f")
    print(f"\nplanted errors in {n} good notes")
    for k in ex.QUESTIONS:
        x, clean = p[p.planted == k], p[p.planted == "none"]
        print(f"  {k:9s} caught by its own question {np.mean(x[k] >= LIMIT):.0%}, by any question {np.mean(x[list(ex.QUESTIONS)].max(axis=1) >= LIMIT):.0%}; score {x[k].median():.2f} broken vs {clean[k].median():.2f} good")
    print(f"notes {sum(len(r['prob']) for r in rows)}; with a problem at first {sum(len(r['first']['problems']) for r in rows)}, after fixing {sum(len(r['warnings']) for r in rows)}")
    print(f"Hermes ${sum(r['cost_usd'] for r in rows):.3f}, Decision 2 ${d2.cost:.4f}, {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
