"""Three rounds in which Hermes rewrites its own skill for one finding (ecg_guardian/skill_rounds.py). Group 8 only; group 9 stays for the test, group 10 is not touched.

Usage: .venv/Scripts/python.exe scripts/run_skill_rounds.py --max-cost 5 [--show]     Output: results/skill_rounds/ (rounds.html, rounds.json, skill.json)
"""
import argparse
import base64
import hashlib
import json
import pickle
import re
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from queue import Queue

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent)); sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_second_look as sl  # noqa: E402
from ecg_guardian import examples as ex, learning as ln, review as rv, skill_rounds as sr  # noqa: E402
from ecg_guardian.config import CACHE_DIR, PROJECT_DIR, RESULTS_DIR  # noqa: E402
from ecg_guardian.doctor import flat  # noqa: E402
from ecg_guardian.hermes import Hermes  # noqa: E402
from ecg_guardian.labels import load_metadata  # noqa: E402
from ecg_guardian.signals import load_hi  # noqa: E402
from run_better_prompt import LIMIT, OWN, SYSTEM  # noqa: E402
from run_with_examples import parts  # noqa: E402

F, RESERVE, WORKERS, ROUNDS, PAIRS = "asmi", .17, 6, 3, 4
read = lambda t: json.loads(t[t.index("{"):t.rindex("}") + 1])


def first_skill(lessons: list[dict]) -> dict:
    """Version 1 = what the last test used: the rules of SKILL.md plus the three lessons."""
    rules, head = [], ""
    for line in (PROJECT_DIR / "skills" / F / "SKILL.md").read_text(encoding="utf-8").split("---", 2)[2].splitlines():
        if line.startswith("## "):
            head = line[3:].strip()
        elif line.strip() and not line.startswith("#") and head != "Definition":
            rules.append(f"{head}: {line.strip().removeprefix('- ')}".replace("not_sure", "not sure"))
    return {"version": 1, "rules": rules + [q["lesson"] for q in lessons], "pictures": lessons}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--max-cost", type=float, required=True); ap.add_argument("--show", action="store_true"); a = ap.parse_args()
    out = RESULTS_DIR / "skill_rounds"; out.mkdir(parents=True, exist_ok=True); loop = RESULTS_DIR / "learning_loop"; lessons = json.loads((loop / "lessons.json").read_text(encoding="utf-8"))[F]
    used = {q["patient"] for k in ("round1", "round2") for q in json.loads((loop / "loop.json").read_text(encoding="utf-8"))["findings"][F][k]}
    sl.DOUBT = .10; d = sl.sure_pairs(8); d = d[d.finding == F]; db = load_metadata(); feats = pickle.loads((CACHE_DIR / "features_agent1_fold8.pkl").read_bytes()); rng = np.random.default_rng(11); X, V, val, pairs = {}, {}, {}, []
    X.update({q["ecg_id"]: x for q, x in zip(lessons, np.nan_to_num(load_hi(db.loc[[q["ecg_id"] for q in lessons]])).astype(float))})
    for p in rng.permutation(d.pair.unique()):                                               # every patient at most once
        two = list(d[d.pair == p].itertuples()); ids = [int(r.ecg_id) for r in two]
        if used & {r.patient for r in two} or any(feats[i]["leads"] is None or feats[i]["morph"] is None for i in ids):
            continue
        sig = dict(zip(ids, np.nan_to_num(load_hi(db.loc[ids])).astype(float))); m = {i: rv.measure(x) for i, x in sig.items()}
        if any(v is None for v in m.values()):
            continue
        used |= {r.patient for r in two}; X.update(sig); V.update(m); val.update({i: sr.values(flat(feats[i]), sig[i], m[i]) for i in ids}); pairs.append(two)
        if len(pairs) == ROUNDS * PAIRS:
            break
    assert len(pairs) == ROUNDS * PAIRS and not {e["patient_id"] if "patient_id" in e else db.at[e["ecg_id"], "patient_id"] for e in ex.choose()[F]} & used
    plan = []
    for k in range(ROUNDS):
        z = [r for two in pairs[k * PAIRS:(k + 1) * PAIRS] for r in two]; plan.append([z[i] for i in rng.permutation(len(z))])
    R = {int(r.ecg_id): r for z in plan for r in z}; skill = first_skill(lessons)
    print([[(int(r.ecg_id), "yes" if r.says else "no", "wrong" if r.wrong else "right", round(r.doubt, 3)) for r in z] for z in plan]); assert not sr.problems([r for r in skill["rules"]][:sr.MAX_RULES])

    def message(r, s):
        ps = parts(argparse.Namespace(**{**r._asdict(), "text": sl.write_up(r, feats[r.ecg_id], V[r.ecg_id])}), X[r.ecg_id]); at = next(i for i, p in enumerate(ps) if str(p[1]).startswith("THIS PATIENT")); own = OWN.replace("CHECKLIST\n", "")
        pics = [q for le in s["pictures"] if le["patient"] != float(r.patient) for q in (("text", f"AN EARLIER PATIENT YOU JUDGED WRONGLY. The finding was {'PRESENT' if le['says'] != le['wrong'] else 'NOT PRESENT'}. What misled you: {le['missed']}"), ("png", ex.sheet([("Earlier patient", X[le["ecg_id"]])], F)))]
        rules = "\n".join(f"S{i}. {sr.fill(t, val[int(r.ecg_id)])}" for i, t in enumerate(s["rules"], 1))
        return ps[:at] + pics + ps[at:] + [("text", f"CHECKLIST\n{own}\n\nYOUR SKILL for this question. It is about whether the FINDING is present; compare that with the models' answer.\n{rules}")]
    wire = lambda ps: [{"type": "text", "text": v} if k == "text" else {"type": "image_url", "image_url": {"url": "data:image/png;base64," + base64.b64encode(v).decode()}} for k, v in ps]
    if a.show:
        print("\n".join(v if k == "text" else "[picture]" for k, v in message(plan[0][0], skill)[-1:])); return

    store = out / "answers.json"; have = json.loads(store.read_text(encoding="utf-8")) if store.exists() else {}; earlier_cost = sum(q["cost"] for q in have.values())
    workers = [Hermes(out / f"worker_{i}.log") for i in range(WORKERS)]; pool, room, active = Queue(), threading.Condition(), [0]; [pool.put(h) for h in workers]; spent = lambda: earlier_cost + sum(w.total for w in workers)
    state = {"done": False, "now": "round 1", "spent": earlier_cost, "limit": a.max_cost, "rounds": []}; show = lambda: (state.update(spent=spent()), sr.save(state, out)); show()

    def paid(name, ps, system, ask):
        """One paid question: saved answer if we have it, otherwise only if the money lasts for everything that is still running."""
        dg = hashlib.sha256(system.encode()); [dg.update(v.encode() if k == "text" else v) for k, v in ps]; key = dg.hexdigest()[:24]
        if key in have:
            return have[key]
        with room:
            while spent() + RESERVE * (active[0] + 1) > a.max_cost and active[0]:
                room.wait(5)
            if spent() + RESERVE * (active[0] + 1) > a.max_cost:
                print("skipped, cost limit:", name, flush=True); return None
            active[0] += 1
        h = pool.get()
        try:
            row = ask(h, name, wire(ps)); row |= {"cost": h.cost[name], "tokens": h.tokens}
        except Exception as e:  # noqa: BLE001
            print("failed:", name, str(e)[:300], flush=True); return None
        finally:
            pool.put(h)
            with room:
                active[0] -= 1; room.notify_all()
        with room:
            have[key] = row; store.write_text(json.dumps(have, indent=1), encoding="utf-8")
        return row

    def judge(ids, s, into, name):
        def one(i):
            def ask(h, n, msg):
                j = read(h.ask(n, msg, system=SYSTEM, tool=lambda q: rv.look_again(X[i], q), schema=rv.TOOL)); r = R[i]; c = float(j["chance_wrong"])
                return {"ecg_id": i, "patient": float(r.patient), "finding": F, "says": bool(r.says), "wrong": bool(r.wrong), "chance": c, "send": c >= LIMIT, "ok": (c >= LIMIT) == bool(r.wrong), "reason": str(j.get("reason", "")), "checklist": j["checklist"], "version": s["version"]}
            q = paid(f"{name} v{s['version']} {i}", message(R[i], s), SYSTEM, ask)
            if q:
                with room:
                    into.append(q); show()
        with ThreadPoolExecutor(WORKERS) as tp:
            list(tp.map(one, ids))
        return into

    def rewrite(rows, s):
        names = {q["ecg_id"]: chr(65 + n) for n, q in enumerate(rows)}; ps = [("text", "MEASUREMENT NAMES you may use:\n" + "\n".join(f"`{k}`: {t}" for k, (t, _) in sr.VALUES.items()) + "\n\nYOUR CURRENT SKILL\n" + "\n".join(f"{i}. {r}" for i, r in enumerate(s["rules"], 1)) + "\n\nTHIS ROUND'S PATIENTS")]
        for q in rows:
            i = q["ecg_id"]; pushed = ", ".join(f"rule {c['item'][1:]}: {c['effect']}" for c in q["checklist"] if str(c.get("item", "")).startswith("S") and c.get("applies") and c.get("effect") != "none") or "no rule"
            ps.append(("text", f"Patient {names[i]}. The finding is {'PRESENT' if q['says'] != q['wrong'] else 'NOT PRESENT'}. The models said {'YES' if q['says'] else 'NO'} and were {'WRONG' if q['wrong'] else 'RIGHT'}. You {'held the answer back' if q['send'] else 'let the answer through'} ({q['chance']:.0f}% suspicious): {'CORRECT' if q['ok'] else 'YOUR MISTAKE'}.\n"
                               f"Your reason: {q['reason']}\nPushed by: {pushed}\nValues: " + ", ".join(f"{k} {sr.shown(k, val[i])}" for k in sr.VALUES)))
            if not q["ok"]:
                ps.append(("png", ex.sheet([(f"Patient {names[i]}", X[i])], F)))

        def ask(h, n, msg):
            j = read(h.ask(n, msg, system=sr.REWRITE + "\n\n" + sr.FORM))
            for _ in range(2):
                if not (bad := sr.problems(j.get("rules"))):
                    break
                j = read(h.ask(n, "Please correct this and answer with the complete JSON again: " + "; ".join(bad), system=sr.REWRITE + "\n\n" + sr.FORM))
            if bad := sr.problems(j.get("rules")):
                raise ValueError("; ".join(bad))
            why = {str(m.get("patient", ""))[:1]: m for m in j.get("mistakes", [])}
            return {"rules": [re.sub(r"^(S?\d+)[.:]\s*", "", r.strip()) for r in j["rules"]], "changes": [str(c) for c in j.get("changes", [])], "missed": {str(i): str(why.get(k, {}).get("misled_by", "")) for i, k in names.items()}, "visible": {k: bool(m.get("visible", True)) for k, m in why.items()}}
        return paid(f"rewrite v{s['version']}", ps, sr.REWRITE + sr.FORM, ask)

    current, mistakes, next_version = {}, list(lessons), 2
    for k in range(ROUNDS):
        q = {"version": skill["version"], "new": []}; state["rounds"].append(q); state["now"] = f"round {k + 1}, new patients"; judge([int(r.ecg_id) for r in plan[k]], skill, q["new"], "new")
        if len(q["new"]) < len(plan[k]):
            break
        state["now"] = f"round {k + 1}, rewriting the skill"; show(); w = rewrite(sorted(q["new"], key=lambda r: r["ecg_id"]), skill)
        if w is None:
            break
        mistakes += [{**{c: r[c] for c in ("ecg_id", "patient", "finding", "says", "wrong", "send")}, "missed": w["missed"][str(r["ecg_id"])]} for r in q["new"] if not r["ok"]]
        new = {"version": next_version, "rules": w["rules"], "pictures": sr.pictures(mistakes)}; next_version += 1; q |= {"old_rules": skill["rules"], "rules": new["rules"], "changes": w["changes"], "candidate": new["version"], "check": []}
        ids = sr.to_check(q["new"], [r for r in current.values()]); now = {**current, **{r["ecg_id"]: r for r in q["new"]}}; q["before"] = [now[i] for i in ids]; state["now"] = f"round {k + 1}, checking the new skill"; show(); judge(ids, new, q["check"], "check")
        q["kept"] = ln.keep(q["before"], q["check"]); current = {r["ecg_id"]: r for r in q["check"]} if q["kept"] else now; skill = new if q["kept"] else skill; show()
    state["done"] = True; show(); total = spent(); (out / "skill.json").write_text(json.dumps({"first": first_skill(lessons), "final": skill}, indent=1), encoding="utf-8"); [w.close() for w in workers]
    for k, q in enumerate(state["rounds"], 1):
        s = lambda z: f"{sum(r['ok'] for r in z)}/{len(z)} right (stopped {sum(r['send'] for r in z if r['wrong'])}/{sum(r['wrong'] for r in z)} wrong, held back {sum(r['send'] for r in z if not r['wrong'])}/{sum(not r['wrong'] for r in z)} right)"
        print(f"\nround {k}: new patients with skill v{q['version']}: {s(q['new'])}" + (f"\n  check: old {s(q['before'])} -> v{q['candidate']} {s(q['check'])}, kept: {q.get('kept')}" if q.get("check") else "")); [print("  *", c) for c in q.get("changes", [])]
    print(f"\nfinal skill: version {skill['version']}\n" + "\n".join(f"{i}. {r}" for i, r in enumerate(skill["rules"], 1)) + f"\n\nspent ${total:.3f}")


if __name__ == "__main__":
    main()
