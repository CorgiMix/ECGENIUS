"""Hermes builds and corrects a set of small skills per disease (ecg_guardian/skill_set.py).

Usage: .venv/Scripts/python.exe scripts/run_skill_set.py --max-cost 1.50     watch: scripts/live_page.py --events results/skill_set/events.jsonl
Output: results/skill_set/ (events.jsonl, summary.json). The files in skills/ are not changed.
"""
import argparse
import json
import sys
import time
import traceback
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent)); sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_skill_loop import similar_counts  # noqa: E402

from ecg_guardian import rules, skill_loop as sl, skill_set as ss, skill_team as st  # noqa: E402
from ecg_guardian.config import RESULTS_DIR  # noqa: E402
from ecg_guardian.decision_tools import DecisionClient  # noqa: E402
from ecg_guardian.hermes import Hermes  # noqa: E402

OUT = RESULTS_DIR / "skill_set"
ROUND_COST, FINAL_COST = .42, .28          # all three diseases together, estimated from the first run


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--max-cost", type=float, required=True); ap.add_argument("--rounds", type=int, default=5); ap.add_argument("--diseases", default=",".join(sl.FACTS))
    a = ap.parse_args(); todo = a.diseases.split(","); OUT.mkdir(parents=True, exist_ok=True); say = sl.Events(OUT / "events.jsonl"); say("", "run", diseases=todo, rounds=a.rounds, max_cost=a.max_cost)
    d8, d9 = (st.repair(d[d.finding.isin(todo)]) for d in (rules.load_cases(8), rules.load_cases(9))); assert not set(d8.patient) & set(d9.patient)
    near = similar_counts({8: sorted({int(i) for i in d8.ecg_id}), 9: sorted({int(i) for i in d9.ecg_id})}); d2, workers = DecisionClient(OUT / "decision_answers.jsonl", a.max_cost, workers=8), {}
    spent = lambda: d2.cost + sum(h.total for h in workers.values())

    def budget():
        say("", "cost", hermes=sum(h.total for h in workers.values()), decision=d2.cost)
        if spent() >= a.max_cost:
            raise RuntimeError(f"cost limit of ${a.max_cost:.2f} reached")

    def work(f):
        try:
            near_f = {i: v[f] for i, v in near.items()}; h = workers[f] = Hermes(OUT / f"worker_{f}.log")

            def judge(bodies, tick):
                budget(); out = []
                for k in range(0, len(bodies), 16):
                    out += d2.ask_all(lambda b: b, bodies[k:k + 16]); tick(len(out))
                budget(); return out

            def hermes(k, msg):
                budget(); say(f, "message", text=msg); buffer, last = {"delta": "", "thinking": ""}, [time.time()]

                def flush():
                    for kind, t in buffer.items():
                        if t:
                            say(f, kind, text=t); buffer[kind] = ""
                    last[0] = time.time()

                def live(kind, text):
                    buffer[kind] += text
                    if time.time() - last[0] > .15:
                        flush()
                text = h.ask(f"{f}-{k}", msg, system=ss.SYSTEM, live=live); flush(); say(f, "answered", cost=h.total, tokens=h.tokens); budget(); return text

            x8, x9 = (d[d.finding == f].reset_index(drop=True) for d in (d8, d9))
            r = ss.improve(f, x8, near_f, judge, hermes, say, a.rounds, may_go=lambda: spent() + ROUND_COST + FINAL_COST <= a.max_cost)
            r["final_check"] = ss.final_check(f, r, x8, x9, near_f, judge, say); return {k: v for k, v in r.items() if k != "answers"}
        except Exception as e:  # noqa: BLE001
            say(f, "stopped", why=str(e)); traceback.print_exc(); return {"finding": f, "error": str(e)}
        finally:
            if f in workers:
                workers[f].close()

    with ThreadPoolExecutor(3) as pool:
        done = list(pool.map(work, todo))
    say("", "cost", hermes=sum(h.total for h in workers.values()), decision=d2.cost); say("", "done"); (OUT / "summary.json").write_text(json.dumps(done, indent=1, default=float), encoding="utf-8")
    for r in done:
        print(f"\n{r['finding']}: {r.get('error') or ''}")
        for v in r.get("history", []):
            print(f"  round {v['round']}: " + (str(v["failed"]) if "failed" in v else f"together {v['auroc_old']:.3f} -> {v['auroc_new']:.3f} (learning patients) | lesson: {v['lesson'][:260]}"))
            for t in v.get("skills", []):
                print(f"     {'KEPT   ' if t['kept'] else 'dropped'} {'new' if t['new'] else '   '} {t['name']:32} alone {t['alone']:.2f} adds {1000 * t['adds']:+.1f} | {t['question'][:110]}")
        if c := r.get("final_check"):
            print(f"  GROUP 9, {c['n']} patients, {c['present']} present. Ours alone {c['ours']:.3f}")
            for k, v in [*((k, v["together"]) for k, v in c["rows"].items()), ("corrected vs first", c["corrected_vs_first"])]:
                print(f"    {k:28} {v['auroc_old']:.3f} -> {v['auroc_new']:.3f}, error drop {1000 * v['gain']:+.1f} [{1000 * v['lo']:+.1f}, {1000 * v['hi']:+.1f}], sure {v['better_in']:.0%}" + (f", skills alone {c['rows'][k]['alone']:.3f}" if k in c["rows"] else ""))
            print("    each skill alone:", {k: round(v, 2) for k, v in c["each_alone"].items()})
    print(f"\nHermes ${sum(h.total for h in workers.values()):.3f}, Decision 2 ${d2.cost:.3f}")


if __name__ == "__main__":
    main()
