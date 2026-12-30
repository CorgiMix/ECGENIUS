"""Same test as run_second_look.py, but now the checker first SEES examples: 4 ECGs with the finding, 4 without, then the patient in the same style.

Usage: .venv/Scripts/python.exe scripts/run_with_examples.py --max-cost 5 [--try-one]     Output: results/second_look_examples/
"""
import argparse
import base64
import hashlib
import json
import pickle
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from queue import Queue

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent)); sys.path.insert(0, str(Path(__file__).resolve().parent))
from ecg_guardian import decision_tools as dt, examples as ex, review as rv  # noqa: E402
from ecg_guardian.agent_findings import NAMES  # noqa: E402
from ecg_guardian.config import CACHE_DIR, RESULTS_DIR  # noqa: E402
from ecg_guardian.hermes import Hermes  # noqa: E402
from ecg_guardian.labels import load_metadata  # noqa: E402
from ecg_guardian.signals import load_hi  # noqa: E402
from run_second_look import SYSTEM, question, result, sure_pairs, write_up  # noqa: E402

SEE = """

You first see example ECGs of other patients with the known answer: four WITH the finding (two clear, two mild) and four WITHOUT it, most of them with something that looks similar. Then you see this patient, drawn in the same style and at the same scale.
Compare the shapes: does this patient look more like the YES or the NO examples, and in which lead? The examples are typical, not perfect: judge this patient, do not just count similarities."""
STYLE = {True: "Each picture shows 10 seconds of leads II and V1.", False: "Each picture shows the average beat of the leads that matter for this question, side by side."}
SCALE = " One large square is 0.2 s wide and 0.5 mV high; one small square is 0.04 s and 0.1 mV."


def parts(r, x) -> list[tuple[str, object]]:
    """[(kind, text or png)]. The examples come first and are identical for every patient with this question, so the provider can cache them."""
    n = NAMES[r.finding]; out = [("text", f"EXAMPLES for: {n}. " + STYLE[r.finding in ex.RHYTHM] + SCALE)]
    for caption, png in ex.example_pictures(r.finding):
        out += [("text", caption), ("png", png)]
    return out + [("text", "THIS PATIENT, same style:"), ("png", ex.sheet([("This patient", x)], r.finding)), ("text", r.text)]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--max-cost", type=float, required=True); ap.add_argument("--try-one", action="store_true"); a = ap.parse_args()
    out = RESULTS_DIR / "second_look_examples"; out.mkdir(parents=True, exist_ok=True); old = RESULTS_DIR / "second_look"; before_h = pd.DataFrame(json.loads((old / "hermes.json").read_text(encoding="utf-8"))); before_d = pd.read_csv(old / "decision2.csv")
    d = sure_pairs(); d = d[d.pair.isin(before_d.pair)].reset_index(drop=True); assert (d.ecg_id.values == before_d.ecg_id.values).all() and (d.finding.values == before_d.finding.values).all()
    db = load_metadata(); feats = pickle.loads((CACHE_DIR / "features_agent1_fold9.pkl").read_bytes()); ids = sorted(d.ecg_id.unique()); X = {}
    for s in range(0, len(ids), 50):
        X.update({i: np.nan_to_num(x).astype(float) for i, x in zip(ids[s:s + 50], load_hi(db.loc[ids[s:s + 50]]))})
    d["text"] = [write_up(r, feats[r.ecg_id], rv.measure(X[r.ecg_id])) for r in d.itertuples()]
    train = {e["ecg_id"] for rows in ex.choose().values() for e in rows}; assert not set(db.loc[list(train), "patient_id"]) & set(db.loc[ids, "patient_id"])      # no patient is both example and test
    mine = d[d.pair.isin(before_h.pair)].sort_values(["finding", "pair"]); assert len(mine) == 60
    if a.try_one:
        mine = mine[mine.finding == "imi"].head(1)
    else:
        d2 = dt.DecisionClient(out / "decision_answers.jsonl", .8, workers=6); t = time.time(); image = lambda b: {"type": "image", "data": base64.b64encode(b).decode(), "mime_type": "image/png", "resolution": "high"}
        d["d2_examples"] = [q["wrong"] for q in d2.ask_all(lambda r: {"model": dt.MODEL, "input": [{"type": "text", "text": v} if k == "text" else image(v) for k, v in parts(r, X[r.ecg_id])], "questions": question(r)}, list(d.itertuples()))]
        d["send"] = d.d2_examples >= .5; d.drop(columns="text").to_csv(out / "decision2.csv", index=False); result("Decision 2, before (picture)", before_d, "d2_picture", "send_picture"); result("Decision 2, with examples", d, "d2_examples", "send"); print(f"Decision 2 ${d2.cost:.3f}, {time.time() - t:.0f} s", flush=True)
    spent_d2 = 0 if a.try_one else d2.cost; workers = [Hermes(out / f"worker_{i}.log") for i in range(1 if a.try_one else 5)]; pool, lock = Queue(), threading.Lock(); [pool.put(h) for h in workers]
    saved = out / "hermes.json"; have = {q["key"]: q for q in json.loads(saved.read_text(encoding="utf-8"))} if saved.exists() else {}; done = []

    def look(r, h):
        x = X[r.ecg_id]; content, digest = [], hashlib.sha256((SYSTEM + SEE + json.dumps(rv.TOOL)).encode())
        for k, v in parts(r, x):
            digest.update(v.encode() if k == "text" else v); content.append({"type": "text", "text": v} if k == "text" else {"type": "image_url", "image_url": {"url": "data:image/png;base64," + base64.b64encode(v).decode()}})
        key = digest.hexdigest()[:24]
        if key in have:
            with lock:
                done.append({**have[key], "pair": int(r.pair)})
            return
        looked = []

        def tool(args):
            looked.append(args); return rv.look_again(x, args)
        try:
            s = f"seen {r.Index}"; text = h.ask(s, content, system=SYSTEM + SEE, tool=tool, schema=rv.TOOL); j = json.loads(text[text.index("{"):text.rindex("}") + 1])
            row = {"key": key, "tokens": h.tokens, "cost": h.cost[s], "pair": int(r.pair), "ecg_id": int(r.ecg_id), "finding": r.finding, "says": bool(r.says), "wrong": bool(r.wrong), "chance": float(j["chance_wrong"]), "send": bool(j["send_to_cardiologist"]), "reason": j.get("reason", ""), "looked": looked}
            with lock:
                done.append(row); saved.write_text(json.dumps(done + [q for k, q in have.items() if k not in {z["key"] for z in done}], indent=1), encoding="utf-8")
        except Exception as e:  # noqa: BLE001
            print("failed:", r.ecg_id, r.finding, str(e)[:300], flush=True)

    active, room = [0], threading.Condition(); PAIR = .22                                    # the most one pair should cost; reserved before it starts

    def fits():
        return spent_d2 + sum(w.total for w in workers) + PAIR * (active[0] + 1) <= a.max_cost

    def one_finding(rows):                                                                   # one after another, so the second patient finds the examples in the cache
        h = pool.get()
        try:
            for k in range(0, len(rows), 2):
                with room:
                    while not fits() and active[0]:
                        room.wait(5)
                    if not fits():
                        print("skipped, cost limit:", rows[k].finding, len(rows) - k, "cases", flush=True); return
                    active[0] += 1
                try:
                    [look(r, h) for r in rows[k:k + 2]]
                finally:
                    with room:
                        active[0] -= 1; room.notify_all()
        finally:
            pool.put(h)
    with ThreadPoolExecutor(len(workers)) as pool_:
        list(pool_.map(one_finding, sorted(([*g.itertuples()] for _, g in mine.groupby("finding")), key=len, reverse=True)))
    h = pd.DataFrame(done); cost = sum(w.total for w in workers); [w.close() for w in workers]; print("Hermes tokens per case:", pd.DataFrame(list(h.tokens)).mean().round().to_dict())
    if a.try_one:
        print(h.iloc[0].to_dict()); print(f"${cost:.3f}"); return
    for name, z in (("Hermes, before", before_h), ("Hermes, with examples", h)):
        z["send50"] = z.chance >= 50; result(name, z, "chance", "send"); result("   sends only from 50%", z, "chance", "send50")
    print(f"Hermes ${cost:.3f} for {len(h)} cases, {np.mean([len(q) for q in h.looked]):.1f} measurements each. Total ${cost + spent_d2:.3f}")


if __name__ == "__main__":
    main()
