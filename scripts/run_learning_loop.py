"""Hermes learns from its own mistakes, with pictures (ecg_guardian/learning.py). Group 8 only; group 9 stays for the test, group 10 is not touched.

Usage: .venv/Scripts/python.exe scripts/run_learning_loop.py --max-cost 5 [--findings asmi,isch,std] [--pairs 3] [--show]     Output: results/learning_loop/ (loop.html, loop.json, lessons.json)
"""
import argparse
import base64
import hashlib
import json
import pickle
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from queue import Queue

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent)); sys.path.insert(0, str(Path(__file__).resolve().parent))
from ecg_guardian import examples as ex, learning as ln, review as rv  # noqa: E402
from ecg_guardian.agent_findings import NAMES  # noqa: E402
from ecg_guardian.config import CACHE_DIR, RESULTS_DIR  # noqa: E402
from ecg_guardian.hermes import Hermes  # noqa: E402
from ecg_guardian.labels import load_metadata  # noqa: E402
from ecg_guardian.signals import load_hi  # noqa: E402
from run_second_look import SYSTEM, sure_pairs, write_up  # noqa: E402
from run_with_examples import SEE, parts  # noqa: E402

RESERVE, WORKERS = .17, 6                                                                    # the most one patient plus its lesson should cost
read = lambda t: json.loads(t[t.index("{"):t.rindex("}") + 1])


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--max-cost", type=float, required=True); ap.add_argument("--findings", default="asmi,isch,std"); ap.add_argument("--pairs", type=int, default=3, help="pairs per round and finding"); ap.add_argument("--show", action="store_true"); a = ap.parse_args()
    out = RESULTS_DIR / "learning_loop"; out.mkdir(parents=True, exist_ok=True); F = a.findings.split(","); d = sure_pairs(8); d = d[d.finding.isin(F)]; db = load_metadata(); feats = pickle.loads((CACHE_DIR / "features_agent1_fold8.pkl").read_bytes()); rng = np.random.default_rng(5); plan, X = {}, {}
    for f in F:
        g = d[d.finding == f]; used, chosen = set(), []
        for p in rng.permutation(g.pair.unique()):                                           # every patient at most once per finding
            two = g[g.pair == p]; ids = [int(i) for i in two.ecg_id]
            if used & set(two.patient) or any(feats[i]["leads"] is None or feats[i]["morph"] is None for i in ids):
                continue
            sig = {i: np.nan_to_num(x).astype(float) for i, x in zip(ids, load_hi(db.loc[ids]))}
            if any(rv.measure(x) is None for x in sig.values()):
                continue
            used |= set(two.patient); X.update(sig); chosen.append(two)
            if len(chosen) == 2 * a.pairs:
                break
        print(f, f"{g.pair.nunique()} pairs available, {len(chosen)} used"); rows = [[r for two in half for r in two.itertuples()] for half in (chosen[:a.pairs], chosen[a.pairs:])]; plan[f] = [[h[i] for i in rng.permutation(len(h))] for h in rows]
    train = {e["ecg_id"] for f in F for e in ex.choose()[f]}; assert not set(db.loc[list(train), "patient_id"]) & {r.patient for v in plan.values() for h in v for r in h}
    if a.show:
        print({f: [[(r.ecg_id, "yes" if r.says else "no", "wrong" if r.wrong else "right", round(r.doubt, 3)) for r in h] for h in v] for f, v in plan.items()}); return
    workers = [Hermes(out / f"worker_{i}.log") for i in range(WORKERS)]; pool, room, active = Queue(), threading.Condition(), [0]; [pool.put(h) for h in workers]
    store = out / "answers.json"; have = json.loads(store.read_text(encoding="utf-8")) if store.exists() else {}; earlier = sum(r["cost"] for r in have.values())
    state = {"done": False, "now": "round 1", "spent": earlier, "limit": a.max_cost, "findings": {f: {} for f in F}}; spent = lambda: earlier + sum(w.total for w in workers); ln.save(state, out)

    def answer(job):
        f, key, r, lessons, learn = job; content, digest = [], hashlib.sha256((SYSTEM + SEE + ln.LEARN + json.dumps(rv.TOOL) + str(learn)).encode()); x = X[r.ecg_id]
        ps = parts(argparse.Namespace(**{**r._asdict(), "text": write_up(r, feats[r.ecg_id], rv.measure(x))}), x); at = next(i for i, p in enumerate(ps) if str(p[1]).startswith("THIS PATIENT"))
        extra = [q for k, le in enumerate(lessons) for q in (("text", ln.lesson_text(k + 1, le)), ("png", ex.sheet([("Earlier patient", X[le["ecg_id"]])], f)))]
        for k, v in ps[:at] + extra + ps[at:]:
            digest.update(v.encode() if k == "text" else v); content.append({"type": "text", "text": v} if k == "text" else {"type": "image_url", "image_url": {"url": "data:image/png;base64," + base64.b64encode(v).decode()}})
        h_key = digest.hexdigest()[:24]; row = have.get(h_key)
        if row is None:
            with room:
                while spent() + RESERVE * (active[0] + 1) > a.max_cost and active[0]:
                    room.wait(5)
                if spent() + RESERVE * (active[0] + 1) > a.max_cost:
                    print("skipped, cost limit:", f, key, r.ecg_id, flush=True); return
                active[0] += 1
            h, s, looked = pool.get(), f"{key} {f} {r.ecg_id}", []

            def tool(args):
                looked.append(args); return rv.look_again(x, args)
            try:
                j = read(h.ask(s, content, system=SYSTEM + SEE + ln.LEARN, tool=tool, schema=rv.TOOL))
                row = {"ecg_id": int(r.ecg_id), "patient": float(r.patient), "finding": f, "says": bool(r.says), "wrong": bool(r.wrong), "chance": float(j["chance_wrong"]), "send": bool(j["send_to_cardiologist"]), "reason": str(j.get("reason", "")), "looked": len(looked)}
                if learn and not ln.is_right(row):
                    try:
                        q = read(h.ask(s, ln.FEEDBACK.format(finding=NAMES[f], truth="present" if r.y == 1 else "not present", verdict="wrong" if r.wrong else "right", decision="send it to the cardiologist" if row["send"] else "let it through"), system=SYSTEM + SEE + ln.LEARN, tool=tool, schema=rv.TOOL))
                        row |= {"missed": str(q.get("missed", "")), "lesson": str(q.get("lesson", "")).strip()}
                    except Exception as e:  # noqa: BLE001
                        print("no lesson:", s, str(e)[:200], flush=True)
                row |= {"cost": h.cost[s], "tokens": h.tokens}
            except Exception as e:  # noqa: BLE001
                print("failed:", s, str(e)[:300], flush=True); return
            finally:
                pool.put(h)
                with room:
                    active[0] -= 1; room.notify_all()
        with room:
            have[h_key] = row; store.write_text(json.dumps(have, indent=1), encoding="utf-8"); state["findings"][f].setdefault(key, []).append(row); state["spent"] = spent(); ln.save(state, out)

    def phase(name, jobs):
        state["now"] = name; ln.save(state, out)
        with ThreadPoolExecutor(WORKERS) as tp:
            list(tp.map(answer, jobs))
    got = lambda f, k: state["findings"][f].get(k, [])
    phase("round 1", [(f, "round1", r, [], True) for i in range(2 * a.pairs) for f in F for r in plan[f][0][i:i + 1]])
    new = {f: ln.lessons_from(got(f, "round1")) for f in F}
    phase("checking the lessons", [(f, "check", r, ln.without(new[f], float(r.patient)), False) for f in F if new[f] for r in plan[f][0] if r.ecg_id in {q["ecg_id"] for q in got(f, "round1")}])
    for f in F:
        if new[f]:
            state["findings"][f]["kept"] = ln.keep(got(f, "round1"), got(f, "check"))
    lessons = {f: new[f] if state["findings"][f].get("kept") else [] for f in F}
    phase("round 2", [(f, "round2", r, lessons[f], True) for i in range(2 * a.pairs) for f in F for r in plan[f][1][i:i + 1]])
    (out / "lessons.json").write_text(json.dumps(lessons, indent=1), encoding="utf-8"); state["done"] = True; state["spent"] = spent(); ln.save(state, out); [w.close() for w in workers]
    for f in F:
        s = state["findings"][f]; print(f"\n{NAMES[f]}: " + ", ".join(f"{k} {sum(map(ln.is_right, s[k]))}/{len(s[k])} right, held back {sum(r['send'] for r in s[k] if r['wrong'])} wrong and {sum(r['send'] for r in s[k] if not r['wrong'])} right answers, Brier {ln.brier(s[k]):.3f}" for k in ("round1", "check", "round2") if s.get(k)) + f" | lessons {len(new[f])}, kept {s.get('kept')}")
        for q in new[f]:
            print("   -", q["lesson"])
    print(f"\nspent ${spent():.3f} for {len(have)} answers")


if __name__ == "__main__":
    main()
