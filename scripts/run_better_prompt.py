"""Does Hermes use its skill and lessons when the prompt forces it to go through them one by one? Same 18 new patients as round 2 of the learning loop.

Two versions with the SAME instructions and pictures: "with" also gets the skill (with this patient's values) and the lessons, "without" does not.
Hermes must answer every rule: does it apply, what do I see, does it make me more or less suspicious. The code sends at 50% or more, not Hermes.
Usage: .venv/Scripts/python.exe scripts/run_better_prompt.py --max-cost 4 [--show | --try-one]     Output: results/better_prompt/ (answers.json, page.html)
"""
import argparse
import base64
import hashlib
import html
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
from ecg_guardian import examples as ex, review as rv  # noqa: E402
from ecg_guardian.agent_findings import NAMES  # noqa: E402
from ecg_guardian.config import CACHE_DIR, PROJECT_DIR, RESULTS_DIR  # noqa: E402
from ecg_guardian.doctor import flat  # noqa: E402
from ecg_guardian.hermes import Hermes  # noqa: E402
from ecg_guardian.labels import load_metadata  # noqa: E402
from ecg_guardian.signals import load_hi  # noqa: E402
from run_second_look import sure_pairs, write_up  # noqa: E402
from run_with_examples import parts  # noqa: E402

LIMIT, RESERVE, WORKERS = 50, .34, 6                                                         # RESERVE: the most one patient (both versions) should cost
SYSTEM = """You are the last check before an automatic ECG answer goes out without a cardiologist seeing it. Two models are sure about ONE question. Some of these sure answers are wrong, many are right.
Your job: how likely is it that the answer is wrong for THIS patient?

You see example ECGs of other patients with the known answer (four WITH the finding, four WITHOUT it, most of these with something that looks similar), then this patient in the same style, then measurements, then a CHECKLIST.

Work in this order:
1. Look at the patient's picture and compare it with the examples, lead by lead.
2. Go through EVERY item of the checklist, in order. For each one decide whether it applies to this patient. Use the tool look_again when a value matters and is close to a cut-off or the signal is noisy; ask for the measurements you need together.
3. Only then give the chance. It must follow from the checklist: items that make you more suspicious raise it, items that make you less suspicious lower it. If the items disagree, say which one weighs more and why.

The answer goes to a cardiologist when chance_wrong is 50 or more, and goes out unchecked when it is lower. So 50 means: I would really want a cardiologist to look at this.

Answer with JSON only:
{"checklist": [{"item": "S1", "applies": true or false, "seen": "what this patient shows, at most 15 words", "effect": "more suspicious" or "less suspicious" or "none"}, ... one entry for every item], "chance_wrong": number from 0 to 100, "reason": "what decided it, naming the items, at most 40 words"}"""
KEYS = {"as_q": ("leads V1-V3 with clear Q waves", 0), "r_v2v3": ("R wave height in V2 plus V3, mV", 2), "qrs_ms": ("QRS width, ms", 0), "sokolow": ("Sokolow-Lyon voltage, mV", 2),
        "st_mv": ("lowest ST level, mV", 3), "st_dep_n": ("leads with ST at -0.05 mV or lower", 0), "t_inv_n": ("leads with T wave inversion", 0)}
OWN = "\n".join(["CHECKLIST", "G1. The strongest sign in this ECG that the models' answer is wrong.", "G2. The strongest sign in this ECG that the models' answer is right.",
                 "G3. Something else in this ECG (another disease, noise, electrode position) that could imitate or hide the finding."])


def skill_items(finding: str, values: dict) -> list[str]:
    """The skill's rules one by one, every measurement name replaced by plain words and this patient's value."""
    text = (PROJECT_DIR / "skills" / finding / "SKILL.md").read_text(encoding="utf-8").split("---", 2)[2]; out, head = [], ""

    def value(k):
        v = values.get("st_min" if k == "st_mv" else k, np.nan); return "not measurable" if not np.isfinite(v) else f"{v:.{KEYS[k][1]}f}"
    for line in text.splitlines():
        if line.startswith("## "):
            head = line[3:].strip()
        elif line.strip() and not line.startswith("#") and head != "Definition":
            line = line.strip().removeprefix("- "); used = dict.fromkeys(k for k in re.findall(r"`(\w+)`", line) + (["qrs_ms"] if "QRS" in line else []))
            rule = re.sub(r"`(\w+)`", lambda m: KEYS[m[1]][0], line).replace("not_sure unless both tools agree", "not sure").replace("not_sure", "not sure")
            out.append(f"{head}: {rule}" + (" THIS PATIENT: " + "; ".join(f"{KEYS[k][0]} = {value(k)}" for k in used) if used else ""))
    return out


def items(finding: str, values: dict, lessons: list[dict]) -> str:
    own = OWN.replace("CHECKLIST\n", "")
    skill = "\n".join(f"S{i}. {t}" for i, t in enumerate(skill_items(finding, values), 1))
    learned = "\n".join(f"L{i}. {q['lesson']} (Learned from picture L{i}: the models said {'YES' if q['says'] else 'NO'} and were {'WRONG' if q['wrong'] else 'RIGHT'}.)" for i, q in enumerate(lessons, 1))
    return f"CHECKLIST\n{own}\n\nYOUR SKILL for this question. It says when the FINDING is present; compare that with the models' answer.\n{skill}\n\nLESSONS from your own earlier mistakes\n{learned}"


def content(r, x, feats, lessons, lesson_x, full: bool) -> list[tuple[str, object]]:
    ps = parts(argparse.Namespace(**{**r._asdict(), "text": write_up(r, feats, rv.measure(x))}), x); at = next(i for i, p in enumerate(ps) if str(p[1]).startswith("THIS PATIENT"))
    pics = [q for k, le in enumerate(lessons, 1) for q in (("text", f"PICTURE L{k}: an earlier patient you judged wrongly. The finding was {'PRESENT' if le['says'] != le['wrong'] else 'NOT PRESENT'}. What you missed: {le['missed']}"), ("png", ex.sheet([("Earlier patient", lesson_x[le["ecg_id"]])], r.finding)))]
    return ps[:at] + (pics if full else []) + ps[at:] + [("text", items(r.finding, flat(feats), lessons) if full else OWN)]


def asked(text: str) -> list[str]:
    return re.findall(r"^([GSL]\d+)\. ", text, re.M)


def right(q, wrong):
    return (q["chance"] >= LIMIT) == wrong


def page(rows, spent, limit, done):
    e = html.escape; box = lambda q, w: "<p class=sub>waiting</p>" if not q else f"<b class={'ok' if right(q, w) else 'bad'}>{'✓' if right(q, w) else '✗'} {'held back' if q['chance'] >= LIMIT else 'let through'}, {q['chance']:.0f}% suspicious</b><p>{e(q['reason'])}</p><ul>" + "".join(
        f"<li class={'up' if 'more' in c['effect'] else 'down' if 'less' in c['effect'] else 'none'}><b>{e(c['item'])}</b> {'' if c['applies'] else '(does not apply) '}{e(c['seen'])} <i>{e(c['effect'])}</i>" for c in q["checklist"]) + "</ul>"
    body = "".join(f"<section><h2>{e(NAMES[r['finding']])}, ECG {r['ecg_id']}</h2><p class=sub>The models said {'yes' if r['says'] else 'no'} and were <b>{'wrong' if r['wrong'] else 'right'}</b>. Old prompt: {r['old_chance']:.0f}%, {'held back' if r['old_send'] else 'let through'}.</p><div class=two><div><h3>Without skill and lessons</h3>{box(r.get('without'), r['wrong'])}</div><div><h3>With skill and lessons</h3>{box(r.get('with'), r['wrong'])}</div></div></section>" for r in rows)
    return f"""<!doctype html><html lang=en><meta charset=utf-8><meta name=viewport content="width=device-width">{'' if done else '<meta http-equiv=refresh content=10>'}<title>New prompt</title><style>
:root{{color-scheme:light dark;--bg:#fff;--ink:#191919;--ink2:#666;--line:#e3e3e3}}@media(prefers-color-scheme:dark){{:root{{--bg:#191919;--ink:#efefef;--ink2:#9c9c9c;--line:#333}}}}body{{background:var(--bg);color:var(--ink);font:15px/1.5 system-ui,sans-serif;max-width:1100px;margin:0 auto;padding:24px 20px 60px}}h1{{font-size:26px;margin:0}}h2{{font-size:19px;margin:28px 0 0}}h2:first-letter{{text-transform:uppercase}}h3{{font-size:15px;margin:10px 0 4px}}
.sub,i{{color:var(--ink2)}}.two{{display:grid;grid-template-columns:repeat(auto-fit,minmax(320px,1fr));gap:28px}}section{{border-bottom:1px solid var(--line);padding-bottom:12px}}ul{{padding-left:18px;font-size:14px}}</style><h1>New prompt, with and without skill and lessons</h1><p class=sub>{'Finished' if done else 'Running'}. {sum('with' in r for r in rows)} of {len(rows)} patients. Spent ${spent:.2f} of ${limit:.2f}. Held back = {LIMIT}% suspicious or more. G = its own signs, S = skill, L = lesson.</p>{body}</html>"""


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--max-cost", type=float, required=True); ap.add_argument("--show", action="store_true"); ap.add_argument("--try-one", action="store_true"); ap.add_argument("--model", default="", help="another model, for example gpt-6.2-sol: only the version with skill and lessons"); ap.add_argument("--effort", default="", help="thinking effort, for example high"); a = ap.parse_args()
    out = RESULTS_DIR / ("better_prompt" + (f"_{a.model}" if a.model else "") + (f"_{a.effort}" if a.effort else "")); out.mkdir(parents=True, exist_ok=True); loop = RESULTS_DIR / "learning_loop"; state = json.loads((loop / "loop.json").read_text(encoding="utf-8"))["findings"]; lessons = json.loads((loop / "lessons.json").read_text(encoding="utf-8"))
    old = {(f, q["ecg_id"]): q for f, s in state.items() for q in s["round2"]}; d = sure_pairs(8); d = [r for r in d.itertuples() if (r.finding, r.ecg_id) in old]; assert len(d) == len(old) == 18
    db = load_metadata(); feats = pickle.loads((CACHE_DIR / "features_agent1_fold8.pkl").read_bytes()); ids = sorted({int(r.ecg_id) for r in d} | {q["ecg_id"] for v in lessons.values() for q in v}); X = {i: np.nan_to_num(x).astype(float) for i, x in zip(ids, load_hi(db.loc[ids]))}
    for r in d:
        assert r.patient not in {q["patient"] for q in lessons[r.finding]}                   # a lesson never comes from the same patient
    d = [r for j in range(6) for f in lessons for r in [q for q in d if q.finding == f][j:j + 1]]
    rows = [{"ecg_id": int(r.ecg_id), "pair": int(r.pair), "finding": r.finding, "says": bool(r.says), "wrong": bool(r.wrong), "old_chance": old[r.finding, r.ecg_id]["chance"], "old_send": old[r.finding, r.ecg_id]["send"]} for r in d]
    build = lambda r, full: content(r, X[r.ecg_id], feats[r.ecg_id], lessons[r.finding], X, full)
    if a.show:
        for f in lessons:
            r = next(q for q in d if q.finding == f); print(f"\n######## {f} {r.ecg_id}\n" + "\n".join(v if k == "text" else "[picture]" for k, v in build(r, True)[-1:]))
        print("\n".join(v[:300] if k == "text" else "[picture]" for k, v in build(d[0], True))); return
    if a.try_one:
        d, rows = d[:1], rows[:1]
    store = out / "answers.json"; have = json.loads(store.read_text(encoding="utf-8")) if store.exists() else {}; earlier = sum(q["cost"] for q in have.values())
    workers = [Hermes(out / f"worker_{i}.log", a.model) for i in range(1 if a.try_one else 2 if len(have) > 12 else WORKERS)]; pool, room, active = Queue(), threading.Condition(), [0]; [pool.put(h) for h in workers]; spent = lambda: earlier + sum(w.total for w in workers)
    save = lambda done: (out / "page.html").write_text(page(rows, spent(), a.max_cost, done), encoding="utf-8"); save(False)

    def one(h, r, row, full):
        ps = build(r, full); x = X[r.ecg_id]; digest = hashlib.sha256((SYSTEM + json.dumps(rv.TOOL)).encode()); msg = []
        for k, v in ps:
            digest.update(v.encode() if k == "text" else v); msg.append({"type": "text", "text": v} if k == "text" else {"type": "image_url", "image_url": {"url": "data:image/png;base64," + base64.b64encode(v).decode()}})
        key, name = digest.hexdigest()[:24], "with" if full else "without"; q = have.get(key)
        if q is None:
            looked, s = [], f"{name} {r.finding} {r.ecg_id}"

            def tool(args):
                looked.append(args); return rv.look_again(x, args)
            t = h.ask(s, msg, system=SYSTEM, tool=tool, schema=rv.TOOL, effort=a.effort)
            try:
                j = json.loads(t[t.index("{"):t.rindex("}") + 1])
            except ValueError as e:                                                          # only the format is repaired; the same session keeps its own judgement
                t = h.ask(s, f"That was not valid JSON ({e}). Send the same answer again as valid JSON, without changing your judgement.", system=SYSTEM, tool=tool, schema=rv.TOOL, effort=a.effort); j = json.loads(t[t.index("{"):t.rindex("}") + 1])
            q = {"chance": float(j["chance_wrong"]), "reason": str(j.get("reason", "")), "looked": len(looked), "cost": h.cost[s], "tokens": h.tokens, "asked": asked(ps[-1][1]),
                 "checklist": [{"item": str(c.get("item", "")).rstrip("."), "applies": bool(c.get("applies")), "seen": str(c.get("seen", "")), "effect": str(c.get("effect", "none"))} for c in j["checklist"]]}
        with room:
            have[key] = q; row[name] = q; store.write_text(json.dumps(have, indent=1), encoding="utf-8"); save(False)

    def both(job):
        k, (r, row) = job
        with room:
            while spent() + RESERVE * (active[0] + 1) > a.max_cost and active[0]:
                room.wait(5)
            if spent() + RESERVE * (active[0] + 1) > a.max_cost:
                print("skipped, cost limit:", r.finding, r.ecg_id, flush=True); return
            active[0] += 1
        h = pool.get()
        try:
            for full in ((True,) if a.model else (True, False) if k % 2 else (False, True)):
                one(h, r, row, full)
        except Exception as e:  # noqa: BLE001
            print("failed:", r.finding, r.ecg_id, str(e)[:300], flush=True)
        finally:
            pool.put(h)
            with room:
                active[0] -= 1; room.notify_all()
    with ThreadPoolExecutor(len(workers)) as tp:
        list(tp.map(both, enumerate(zip(d, rows))))
    save(True); (out / "rows.json").write_text(json.dumps(rows, indent=1), encoding="utf-8"); total = spent(); [w.close() for w in workers]; full = [r for r in rows if "with" in r and "without" in r]
    if a.model:
        gem = {(q["finding"], q["ecg_id"]): q["with"] for q in json.loads((RESULTS_DIR / "better_prompt" / "rows.json").read_text(encoding="utf-8"))}; full = [{**r, "gemini": gem[r["finding"], r["ecg_id"]]} for r in rows if "with" in r]
        for f in [*lessons, "all"]:
            z = [r for r in full if f in ("all", r["finding"])]; print(f"{f:5} n {len(z):2} | " + " | ".join(f"{n}: {sum(right(r[c], r['wrong']) for r in z)} right, stopped {sum(r[c]['chance'] >= LIMIT for r in z if r['wrong'])}/{sum(r['wrong'] for r in z)}, held back {sum(r[c]['chance'] >= LIMIT for r in z if not r['wrong'])}/{sum(not r['wrong'] for r in z)}" for n, c in (("gemini-helium", "gemini"), (a.model, "with"))))
        for r in full:
            print(r["finding"], r["ecg_id"], "models", "WRONG" if r["wrong"] else "right", f"gemini {r['gemini']['chance']:.0f} -> {r['with']['chance']:.0f}", "|", r["with"]["reason"])
        print(f"spent ${total:.3f}, tokens of the last answer {full[-1]['with']['tokens'] if full else None}"); return
    count = lambda z, k: sum((r["old_send"] == r["wrong"]) if k == "old" else ((r["old_chance"] >= LIMIT) == r["wrong"]) if k == "old50" else right(r[k], r["wrong"]) for r in z)
    print(f"\n{'':12}{'n':>4}{'old prompt':>12}{'old at 50%':>12}{'new without':>13}{'new with':>10}")
    for f in [*lessons, "all"]:
        z = [r for r in full if f in ("all", r["finding"])]; print(f"{f:12}{len(z):4}" + "".join(f"{count(z, k):{w}}" for k, w in (("old", 12), ("old50", 12), ("without", 13), ("with", 10))))
    for k in ("without", "with"):
        w, g = [r[k]["chance"] for r in full if r["wrong"]], [r[k]["chance"] for r in full if not r["wrong"]]; auc = np.mean([(p > q) + .5 * (p == q) for p in w for q in g]) if w and g else np.nan
        print(f"{k:8} stopped {sum(c >= LIMIT for c in w)}/{len(w)} wrong, held back {sum(c >= LIMIT for c in g)}/{len(g)} right, mean suspicion {np.mean(w):.0f} / {np.mean(g):.0f}, AUROC {auc:.2f}" if w and g else k)
    got = [(c, r) for r in full for c in r["with"]["checklist"]]; missing = sum(len(set(r["with"]["asked"]) - {c["item"] for c in r["with"]["checklist"]}) for r in full)
    for t, n in (("S", "skill rules"), ("L", "lessons")):
        z = [c for c, _ in got if c["item"].startswith(t)]; print(f"{n}: answered {len(z)}, said to apply {sum(c['applies'] for c in z)}, changed its suspicion {sum(c['effect'] != 'none' for c in z)}")
    print(f"items it skipped: {missing}; decision differs between the versions: {sum((r['with']['chance'] >= LIMIT) != (r['without']['chance'] >= LIMIT) for r in full)} of {len(full)}, mean change {np.mean([abs(r['with']['chance'] - r['without']['chance']) for r in full]):.0f} points")
    print(f"spent ${total:.3f}")


if __name__ == "__main__":
    main()
