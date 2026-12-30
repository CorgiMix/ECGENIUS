"""Do skills make Decision 2 better, and does that make our probability better? (ecg_guardian/skill_team.py)

Usage: .venv/Scripts/python.exe scripts/run_skill_team.py --max-cost 1.50     watch: scripts/live_page.py --events results/skill_team/events.jsonl
Output: results/skill_team/ (events.jsonl, summary.json, <disease>/*.md). The files in skills/ are not changed.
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

from ecg_guardian import rules, skill_loop as sl, skill_team as st  # noqa: E402
from ecg_guardian.config import PROJECT_DIR, RESULTS_DIR  # noqa: E402
from ecg_guardian.decision_tools import DecisionClient  # noqa: E402
from ecg_guardian.hermes import Hermes  # noqa: E402

OUT = RESULTS_DIR / "skill_team"
ROUND_COST, FINAL_COST = .36, .22          # all three diseases together, estimated from the first run


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--max-cost", type=float, required=True); ap.add_argument("--rounds", type=int, default=6); ap.add_argument("--diseases", default=",".join(sl.FACTS))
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
                    out += [x[f] for x in d2.ask_all(lambda b: b, bodies[k:k + 16])]; tick(len(out))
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
                text = h.ask(f"{f}-{k}", msg, system=st.SYSTEM, live=live); flush(); say(f, "answered", cost=h.total, tokens=h.tokens); budget(); return text

            x8, x9 = (d[d.finding == f].reset_index(drop=True) for d in (d8, d9)); skill = (PROJECT_DIR / "skills" / f / "SKILL.md").read_text(encoding="utf-8")
            r = st.improve(f, x8, near_f, skill, judge, hermes, say, a.rounds, may_go=lambda: spent() + ROUND_COST + FINAL_COST <= a.max_cost)
            folder = OUT / f; folder.mkdir(exist_ok=True); (folder / "start.md").write_text(skill, encoding="utf-8"); (folder / f"learned_{r['final_name']}.md").write_text(r["final"], encoding="utf-8")
            for v in (t for x in r["history"] for t in x.get("tries", [])):
                (folder / f"try_{v['name']}.md").write_text(v["skill"], encoding="utf-8")
            r["final_check"] = st.final_check(f, r, x8, x9, near_f, judge, say); return {k: v for k, v in r.items() if k not in ("answers", "order")}
        except Exception as e:  # noqa: BLE001
            say(f, "stopped", why=str(e)); traceback.print_exc(); return {"finding": f, "error": str(e)}
        finally:
            if f in workers:
                workers[f].close()

    with ThreadPoolExecutor(3) as pool:
        done = list(pool.map(work, todo))
    say("", "cost", hermes=sum(h.total for h in workers.values()), decision=d2.cost); say("", "done"); (OUT / "summary.json").write_text(json.dumps(done, indent=1, default=float), encoding="utf-8")
    for r in done:
        print(f"\n{r['finding']}: " + (r.get("error") or f"learned skill {r['final_name']}, {'kept' if r['kept'] else 'never clearly better in learning'}"))
        for v in r.get("history", []):
            print(f"  round {v['round']}: " + (str(v["failed"]) if "failed" in v else f"best {v['picked']} {'KEPT' if v['kept'] else 'rejected'}; reader alone {v['alone_start']:.3f} -> {v['alone_new']:.3f}; together {v['auroc_old']:.3f} -> {v['auroc_new']:.3f}, sure {v['better_in']:.0%}"))
            for t in v.get("tries", []):
                print(f"     {t['name']} alone {t['alone']:.3f} gain {1000 * t['gain']:+.1f} | {t['idea'][:170]}")
        if c := r.get("final_check"):
            print(f"  GROUP 9, {c['n']} patients, {c['present']} present. Ours alone {c['ours']:.3f}")
            for k, v in c["rows"].items():
                t = v["together"]; print(f"    {k:15} alone {v['alone']:.3f} | together {t['auroc_new']:.3f}, error drop {1000 * t['gain']:+.1f} [{1000 * t['lo']:+.1f}, {1000 * t['hi']:+.1f}], sure {t['better_in']:.0%}")
            for k in ("learned_vs_none", "learned_vs_start"):
                t = c[k]; print(f"    reader alone, {k}: error drop {1000 * t['gain']:+.1f} [{1000 * t['lo']:+.1f}, {1000 * t['hi']:+.1f}]")
    print(f"\nHermes ${sum(h.total for h in workers.values()):.3f}, Decision 2 ${d2.cost:.3f}")


if __name__ == "__main__":
    main()
