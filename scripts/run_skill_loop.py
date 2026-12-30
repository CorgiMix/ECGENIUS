"""Hermes improves three skills from real mistakes (ecg_guardian/skill_loop.py). Watch it with scripts/live_page.py.

Learning and testing use fold 8. Each disease's first and final skill are then compared once on fold 9.
Usage: .venv/Scripts/python.exe scripts/run_skill_loop.py --max-cost 1.50
Output: results/skill_loop/ (events.jsonl, summary.json, <disease>/v*.md). The files in skills/ are not changed.
"""
import argparse
import json
import pickle
import sys
import time
import traceback
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from ecg_guardian import doctor, rules, skill_loop as sl  # noqa: E402
from ecg_guardian.agent_findings import FINDINGS, label  # noqa: E402
from ecg_guardian.config import CACHE_DIR, PROJECT_DIR, RESULTS_DIR  # noqa: E402
from ecg_guardian.decision_tools import DecisionClient  # noqa: E402
from ecg_guardian.hermes import Hermes  # noqa: E402
from ecg_guardian.labels import load_metadata  # noqa: E402

OUT = RESULTS_DIR / "skill_loop"


def similar_counts(ids: dict[int, list[int]]) -> dict[int, dict[str, int]]:
    path = OUT / "similar.json"; have = {int(k): v for k, v in json.loads(path.read_text()).items()} if path.exists() else {}
    if missing := {f: [i for i in x if i not in have] for f, x in ids.items()}:
        if any(missing.values()):
            load = lambda f: pickle.loads((CACHE_DIR / f"features_agent1_fold{f}.pkl").read_bytes()); db, past = load_metadata(), {}
            for k in range(1, 8):
                past |= load(k)
            memory = doctor.Memory(list(past.values()), {f: np.array([label(c, f) for c in db.loc[list(past), "scp_codes"]]) for f in FINDINGS})
            for f, x in missing.items():
                F = load(f); have |= {i: {k: n for k, (n, _) in memory.look_up(F[i]).items() if k in sl.FACTS} for i in x}
            path.write_text(json.dumps(have))
    return have


def final_check(f, r, x8, x9, near, judge, say) -> dict:
    """First and final skill, once, on fold 9. The scale is learned on fold 8."""
    say(f, "final_start", version=r["version"], n=len(x9), present=int(x9.y.sum()))
    text = [[sl.facts(row, f, near[int(row.ecg_id)]) for row in d.itertuples()] for d in (x8, x9)]
    ask = lambda skill: tuple(np.array(judge([sl.judge_request(skill, t, f) for t in part], lambda k, n=len(part): say(f, "progress", done=k, n=n))) for part in text)
    old = ask(r["first"]); new = ask(r["final"]) if r["version"] else old
    out = {"first_vs_final": sl.compare(x8, x9, old, new), "adds_to_probability": sl.adds(x8, x9, new), "n": len(x9), "present": int(x9.y.sum())}
    say(f, "final", version=r["version"], **out); return out


def learned(f) -> dict:
    """What an earlier run learned, read back from its events."""
    events = [e for e in map(json.loads, (OUT / "events.jsonl").read_text(encoding="utf-8").splitlines()) if e["disease"] == f]
    ideas = {e["round"]: e for e in events if e["kind"] == "proposed"}; r = {"finding": f, "first": next(e["skill"] for e in events if e["kind"] == "start"), "version": 0, "history": []}; r["final"] = r["first"]
    for e in events:
        if e["kind"] == "verdict":
            h = {k: v for k, v in e.items() if k not in ("t", "disease", "kind")} | {"idea": ideas[e["round"]]["idea"], "skill": ideas[e["round"]]["skill"]}; r["history"].append(h)
            if e["kept"]:
                r["final"], r["version"] = h["skill"], e["round"]
    return r


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--max-cost", type=float, required=True); ap.add_argument("--rounds", type=int, default=3); ap.add_argument("--diseases", default=",".join(sl.FACTS)); ap.add_argument("--final-only", action="store_true", help="only the fold 9 check of what the last run learned")
    a = ap.parse_args(); todo = a.diseases.split(","); OUT.mkdir(parents=True, exist_ok=True); old_runs = {f: learned(f) for f in todo} if a.final_only else {}; say = sl.Events(OUT / "events.jsonl", keep=a.final_only)
    if not a.final_only:
        say("", "run", diseases=todo, rounds=a.rounds, max_cost=a.max_cost); say("", "note", text="Loading patients and finding similar past ECGs")
    d8, d9 = (d[d.finding.isin(todo)] for d in (rules.load_cases(8), rules.load_cases(9))); assert not set(d8.patient) & set(d9.patient)
    near = similar_counts({8: sorted({int(i) for i in d8.ecg_id}), 9: sorted({int(i) for i in d9.ecg_id})})
    d2, workers = DecisionClient(OUT / "decision_answers.jsonl", a.max_cost, workers=8), {}
    spent = lambda: d2.cost + sum(h.total for h in workers.values())

    def budget():
        say("", "cost", hermes=sum(h.total for h in workers.values()), decision=d2.cost)
        if spent() >= a.max_cost:
            raise RuntimeError(f"cost limit of ${a.max_cost:.2f} reached")

    def work(f):
        try:
            skill = (PROJECT_DIR / "skills" / f / "SKILL.md").read_text(encoding="utf-8"); near_f = {i: v[f] for i, v in near.items()}

            def judge(bodies, tick):
                budget(); out = []
                for k in range(0, len(bodies), 16):
                    out += [x[f] for x in d2.ask_all(lambda b: b, bodies[k:k + 16])]; tick(len(out))
                budget(); return out

            x8, x9 = (d[d.finding == f].reset_index(drop=True) for d in (d8, d9))
            if a.final_only:
                r = old_runs[f]; r["final_check"] = final_check(f, r, x8, x9, near_f, judge, say); return r
            h = workers[f] = Hermes(OUT / f"worker_{f}.log")

            def hermes(msg):
                budget(); say(f, "message", text=msg); buffer, last = {"delta": "", "thinking": ""}, [time.time()]

                def live(kind, text):
                    buffer[kind] += text
                    if time.time() - last[0] > .15:
                        flush()

                def flush():
                    for k, t in buffer.items():
                        if t:
                            say(f, k, text=t); buffer[k] = ""
                    last[0] = time.time()
                text = h.ask(f, msg, system=sl.SYSTEM, live=live); flush(); say(f, "answered", cost=h.total, tokens=h.tokens); budget(); return text

            r = sl.improve(f, x8, near_f, skill, judge, hermes, lambda *p, **k: say(*p, **k), a.rounds)
            folder = OUT / f; folder.mkdir(exist_ok=True); (folder / "v0.md").write_text(r["first"], encoding="utf-8")
            for v in r["history"]:
                if "skill" in v:
                    (folder / f"v{v['round']}{'' if v['kept'] else '_rejected'}.md").write_text(v["skill"], encoding="utf-8")
            r["final_check"] = final_check(f, r, x8, x9, near_f, judge, say); return r
        except Exception as e:  # noqa: BLE001
            say(f, "stopped", why=str(e)); traceback.print_exc(); return {"finding": f, "error": str(e)}
        finally:
            if f in workers:
                workers[f].close()

    with ThreadPoolExecutor(3) as pool:
        done = list(pool.map(work, todo))
    say("", "cost", hermes=sum(h.total for h in workers.values()), decision=d2.cost); say("", "done")
    (OUT / "summary.json").write_text(json.dumps(done, indent=1, default=float), encoding="utf-8")
    for r in done:
        print(f"\n{r['finding']}: " + (r.get("error") or f"final skill v{r['version']}"))
        for v in r.get("history", []):
            print(f"  round {v['round']}: " + (v.get("failed") or f"{'KEPT' if v['kept'] else 'rejected'} AUROC {v['auroc_old']:.3f} -> {v['auroc_new']:.3f}, better in {v['better_in']:.0%} | {v['idea'][:200]}"))
        for k, v in (r.get("final_check") or {}).items():
            if isinstance(v, dict):
                print(f"  group 9, {k}: AUROC {v['auroc_old']:.3f} -> {v['auroc_new']:.3f}, error drop {v['gain']:+.4f} [{v['lo']:+.4f}, {v['hi']:+.4f}]")
    print(f"\nHermes ${sum(h.total for h in workers.values()):.3f}, Decision 2 ${d2.cost:.3f}")


if __name__ == "__main__":
    main()
