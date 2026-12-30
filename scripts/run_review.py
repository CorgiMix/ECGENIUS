"""Can Hermes tell whether an ECG report can be trusted, and does the correction loop help? (ecg_guardian/review.py)

Every case is answered twice by the same model: once from the report alone, once with the loop (measure again + checker + fix).
Usage: .venv/Scripts/python.exe scripts/run_review.py --max-cost 1.50 [--fold 9] [--sets 4]     watch: scripts/live_page.py --page web/review.html --events results/review/events.jsonl
Output: results/review/ (events.jsonl, answers.json)
"""
import argparse
import json
import sys
import threading
import time
import traceback
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from queue import Queue

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from ecg_guardian import review as rv, rules, skill_loop as sl  # noqa: E402
from ecg_guardian.agent_findings import NAMES  # noqa: E402
from ecg_guardian.config import RESULTS_DIR  # noqa: E402
from ecg_guardian.decision_tools import DecisionClient  # noqa: E402
from ecg_guardian.hermes import Hermes  # noqa: E402
from ecg_guardian.labels import load_metadata  # noqa: E402
from ecg_guardian.signals import load_hi  # noqa: E402

ONE_SET = ["clean", "rate", "axis", "qrs", "arms", "lead", "chest", "clean"]


def build(fold: int, sets: int, seed: int) -> list[dict]:
    """Different patients, one error each, in repeated sets so that a run that stops early is still balanced."""
    rng = np.random.default_rng(seed); d = rules.load_cases(fold).sample(frac=1, random_state=seed).drop_duplicates("patient"); d = d[d.finding.isin(["lafb", "asmi", "imi", "isch", "lvh", "irbbb", "std", "ami"])]; db, want, out = load_metadata(), [k for n in range(sets) for k in (ONE_SET if n % 2 == 0 else ONE_SET[::-1])], []
    for start in range(0, len(d), 40):
        part = d.iloc[start:start + 40]
        for r, x in zip(part.itertuples(), load_hi(db.loc[part.ecg_id])):
            x = np.nan_to_num(x).astype(float)
            if len(out) == len(want):
                return out
            if rv.clean_enough(x, rv.measure(x)):
                y, v, truth = rv.plant(x, want[len(out)], rng); out.append({"id": f"case {len(out) + 1}", "ecg_id": int(r.ecg_id), "finding": r.finding, "x": y, "v": v, "truth": truth, "report": rv.report(v, r.finding, r.prob, r.ecgfounder, r.xgboost)})
    raise RuntimeError(f"only {len(out)} clean ECGs found")


SMALL = {"clean": "no error", "real": "real wrong axis from our own data", "rate": "heart rate 20% too high", "axis": "axis off by 50 degrees", "qrs": "QRS 30 ms too wide", "chest": "V3 and V6 swapped (not on the checklist)"}
SMALL_ORDER = "real clean qrs chest clean rate real clean axis qrs".split() + "clean real chest clean rate real qrs clean axis real".split() + "clean qrs real clean chest rate clean axis real clean".split()


def build_small(seed: int) -> list[dict]:
    """30 patients who were not in the first test. The order is fixed here, before any result."""
    d = rules.load_cases(9); used = set(d[d.ecg_id.isin([c["ecg_id"] for c in build(9, 2, 11)])].patient); d = d[~d.patient.isin(used) & d.finding.isin(["lafb", "asmi", "imi", "isch", "lvh", "irbbb", "std", "ami"])].sample(frac=1, random_state=seed).drop_duplicates("patient")
    lead_axis = np.degrees(np.arctan2((d.R_aVF - d.S_aVF) * 2 / 3 ** .5, d.R_I - d.S_I)); wrong = ((d.axis_deg - lead_axis + 180) % 360 - 180).abs() > 60; db, out = load_metadata(), {}
    def take(rows, kinds):
        k = 0
        for start in range(0, len(rows), 40):
            part = rows.iloc[start:start + 40]
            for r, x in zip(part.itertuples(), load_hi(db.loc[part.ecg_id])):
                if k == len(kinds):
                    return
                x = np.nan_to_num(x).astype(float); v = rv.measure(x)
                if not rv.clean_enough(x, v) or (kinds[k][1] == "chest" and v["m"]["s_depth"][8] < v["m"]["s_depth"][11] + .5):
                    continue
                y, v, truth = rv.plant_small(x, kinds[k][1], float(r.axis_deg)); n = kinds[k][0] + 11
                out[n] = {"id": f"case {n}", "ecg_id": int(r.ecg_id), "finding": r.finding, "x": y, "v": v, "truth": truth, "report": rv.report(v, r.finding, r.prob, r.ecgfounder, r.xgboost)}; k += 1
        raise RuntimeError(f"only {k} of {len(kinds)} ECGs found")
    todo = list(enumerate(SMALL_ORDER)); chest_first = lambda t: t[1] != "chest"
    take(d[wrong], [t for t in todo if t[1] == "real"]); take(d[~wrong & d.axis_deg.notna()], sorted([t for t in todo if t[1] != "real"], key=chest_first)); return [out[n] for n in sorted(out)]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--max-cost", type=float, required=True); ap.add_argument("--fold", type=int, default=9); ap.add_argument("--sets", type=int, default=4); ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--small", action="store_true", help="the second test: 30 new patients, small and real errors"); ap.add_argument("--show", action="store_true", help="only build the cases, no paid calls"); ap.add_argument("--effort", default=""); ap.add_argument("--out", type=Path, default=RESULTS_DIR / "review"); ap.add_argument("--first", type=int, default=0, help="only the first N cases"); ap.add_argument("--only", default="", help="continue an earlier run with these case numbers, e.g. 7,10"); a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True); cases = (build_small(a.seed) if a.small else build(a.fold, a.sets, a.seed))[:a.first or None]
    if a.show:
        for c in cases:
            t = c["v"]["told"]; print(c["id"], c["ecg_id"], c["finding"], c["truth"], {k: round(float(z)) for k, z in t.items()}, "code finds it:", rv.score(rv.code_check(c["x"], c["v"]), c["truth"]))
        return
    only = {f"case {n}" for n in a.only.split(",") if n}; say = sl.Events(a.out / "events.jsonl", keep=bool(only)); everything = cases; cases = [c for c in cases if not only or c["id"] in only]
    only or say("", "run", max_cost=a.max_cost, cases=[{"id": c["id"], "finding": NAMES[c["finding"]], "kind": c["truth"]["kind"], "planted": SMALL[c["truth"]["group"]] if a.small else rv.KINDS[c["truth"]["kind"]] + (f" ({c['truth']['lead']})" if c["truth"]["lead"] else ""), "report": c["report"]} for c in everything])
    d2, workers, pool, costs = DecisionClient(a.out / "decision_answers.jsonl", a.max_cost, workers=2), [Hermes(a.out / f"worker_{i}.log") for i in range(4)], Queue(), []; [pool.put(h) for h in workers]; lock = threading.Lock(); stop = threading.Event()
    spent = lambda: d2.cost + sum(h.total for h in workers)

    def work(c):
        with lock:
            need = 1.15 * max(costs, default=.085) * (min(4, len(cases)))
            if stop.is_set() or (spent() + need > a.max_cost and len(cases) * .085 > a.max_cost):       # a small batch that fits is not cut short
                stop.set(); say(c["id"], "skipped"); return None
        h, before, res = pool.get(), 0.0, {}
        try:
            before = h.total; code = rv.score(rv.code_check(c["x"], c["v"]), c["truth"]); say(c["id"], "code", **code)
            for arm in ("single", "loop"):
                tell = lambda kind, arm=arm, **k: say(c["id"], kind, arm=arm, **k); tell("begin"); buf, last = [""], [time.time()]

                def hermes(msg, tool, arm=arm, tell=tell, buf=buf, last=last):
                    def live(kind, text):
                        buf[0] += text if kind == "delta" else ""
                        if buf[0] and time.time() - last[0] > .2:
                            tell("delta", text=buf[0]); buf[0], last[0] = "", time.time()
                    text = h.ask(f"{c['id']} {arm}", msg, system=rv.SYSTEM + (rv.WITH_TOOL if arm == "loop" else ""), tool=tool, schema=rv.TOOL, live=live, effort=a.effort)
                    if buf[0]:
                        tell("delta", text=buf[0]); buf[0] = ""
                    say("", "cost", hermes=sum(w.total for w in workers), decision=d2.cost); return text
                t = time.time(); start = h.total; ans, log = rv.review(c["report"], c["x"], hermes, d2.ask, tell, loop=arm == "loop"); s = rv.score(ans, c["truth"]); tell("scored", **s)
                res[arm] = {"answer": ans, **s, **log, "cost": h.total - start, "seconds": time.time() - t}
            costs.append(h.total - before); return {k: c[k] for k in ("id", "ecg_id", "finding", "truth", "report")} | {"code": code, **res}
        except Exception as e:  # noqa: BLE001
            say(c["id"], "stopped", why=str(e)); traceback.print_exc(); return None
        finally:
            pool.put(h)

    with ThreadPoolExecutor(4) as ex:
        done = [r for r in ex.map(work, cases) if r]
    if only:
        done = sorted([r for r in json.loads((a.out / "answers.json").read_text(encoding="utf-8")) if r["id"] not in only] + done, key=lambda r: int(r["id"].split()[1]))
    [h.close() for h in workers]; say("", "cost", hermes=sum(h.total for h in workers), decision=d2.cost); say("", "done"); (a.out / "answers.json").write_text(json.dumps(done, indent=1, default=float), encoding="utf-8")
    bad, good = [r for r in done if r["truth"]["kind"] != "clean"], [r for r in done if r["truth"]["kind"] == "clean"]
    print(f"{len(bad)} cases with an error, {len(good)} without. Hermes ${sum(h.total for h in workers):.3f}, Decision 2 ${d2.cost:.3f}")
    for arm in ("single", "loop", "code"):
        print(f"{arm:7} found {sum(r[arm]['found'] for r in bad)}/{len(bad)}, false alarms {sum(r[arm]['alarm'] for r in good)}/{len(good)}, wrong numbers corrected {sum(r[arm]['fixed'] for r in bad)}/{sum(r['truth']['value'] is not None for r in bad)}"
              + (f", ${np.mean([r[arm]['cost'] for r in done]):.3f} and {np.mean([r[arm]['seconds'] for r in done]):.0f} s per case" if arm != "code" else ""))
    for g in dict.fromkeys(r["truth"].get("group", r["truth"]["kind"]) for r in done):
        part = [r for r in done if r["truth"].get("group", r["truth"]["kind"]) == g]; print(f"  {g:6} n={len(part):2} " + ", ".join(f"{arm} right {sum(r[arm]['found'] for r in part)}, value fixed {sum(r[arm]['fixed'] for r in part)}" for arm in ("single", "loop", "code")))
    for r in done:
        print(f"{r['id']:8} {r['truth']['kind']:6}{r['truth']['lead']:3}| " + " | ".join(f"{arm}: {'ok ' if r[arm]['found'] else 'MISS'} {r[arm]['answer'] and r[arm]['answer']['problem']} {r[arm]['answer'] and r[arm]['answer']['lead']} {r[arm]['answer'] and r[arm]['answer']['corrected_value']}" for arm in ("single", "loop")) + f" | code {'ok' if r['code']['found'] else 'MISS'} | measured {len(r['loop']['looked'])}, checker {r['loop']['checker']}")


if __name__ == "__main__":
    main()
