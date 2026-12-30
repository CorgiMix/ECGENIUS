"""Can Decision 2 or Hermes tell when a SURE answer of ECGFounder + XGBoost is wrong? Fold 9.

Every confident mistake is paired with a correct answer: same finding, same yes/no, nearly the same doubt, another patient.
So the probability alone cannot separate a pair (50% = guessing), and every pair a checker gets right is new information.
Usage: .venv/Scripts/python.exe scripts/run_second_look.py --max-cost 4 [--show]     Output: results/second_look/
"""
import argparse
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
from sklearn.model_selection import GroupKFold

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from ecg_guardian import decision_tools as dt, review as rv  # noqa: E402
from ecg_guardian.agent_findings import FINDINGS, NAMES, label  # noqa: E402
from ecg_guardian.combine import Combiner, log_odds  # noqa: E402
from ecg_guardian.config import CACHE_DIR, PROJECT_DIR, RESULTS_DIR  # noqa: E402
from ecg_guardian.doctor import guide  # noqa: E402
from ecg_guardian.hermes import Hermes  # noqa: E402
from ecg_guardian.labels import load_metadata  # noqa: E402
from ecg_guardian.signals import load_hi  # noqa: E402

F, DOUBT = list(FINDINGS), .05
SYSTEM = """You are the last check before an automatic ECG answer goes out without a cardiologist seeing it. Two models are sure about ONE question. Some of these sure answers are wrong, many are right.
Your job: is there a reason in this ECG not to trust the answer? Look for signs against the answer, not only for signs that support it. An unusual value alone is no reason: it must bear on this question.

You have the tool look_again, which measures again on the signal. Use it for the leads and values that matter for this question before you answer.

Answer with JSON only:
{"chance_wrong": number from 0 to 100, "send_to_cardiologist": true or false, "reason": "the most important facts for and against, at most 50 words"}"""


def sure_pairs(fold: int = 9) -> pd.DataFrame:
    read = lambda p: pd.read_csv(p, index_col=0); db = load_metadata(); ef, xg = read(PROJECT_DIR / "data/ecgfounder_probs.csv"), read(PROJECT_DIR / "data/xgboost_probs.csv")
    ids = [i for i in ef.index if db.at[i, "strat_fold"] == fold and i in xg.index]; pat = db.loc[ids, "patient_id"].values; n, k = len(ids), len(F)
    y = np.array([[label(db.at[i, "scp_codes"], f) for f in F] for i in ids], float).ravel(); e, f = np.divmod(np.arange(n * k), k); ok = ~np.isnan(y)
    T, p = np.stack([ef.loc[ids, F].values.ravel(), xg.loc[ids, F].values.ravel()], 1), np.full(n * k, np.nan)
    for tr, te in GroupKFold(5).split(T, groups=pat[e]):                                    # always predicted for patients left out of the fit
        a, b = tr[ok[tr]], te[ok[te]]; p[b] = Combiner().fit(T[a], f[a], y[a], k).predict(T[b], f[b])
    d = pd.DataFrame({"ecg_id": np.array(ids)[e], "patient": pat[e], "finding": np.array(F)[f], "p": p, "ef": T[:, 0], "xgb": T[:, 1], "y": y})[ok]
    d["says"] = d.p > .5; d["doubt"] = np.minimum(d.p, 1 - d.p); d = d[d.doubt <= DOUBT]; d["wrong"] = d.says != (d.y == 1); d["z"] = log_odds(d.doubt.values); out = []
    for (_, _), g in d.groupby(["finding", "says"]):
        right = g[~g.wrong].copy()
        for w in g[g.wrong].sort_values("z", ascending=False).itertuples():
            c = right[right.patient != w.patient]
            if len(c) and abs(c.z - w.z).min() < .25:
                j = abs(c.z - w.z).idxmin(); right = right.drop(j); out += [{**g.loc[w.Index].to_dict(), "pair": w.Index}, {**g.loc[j].to_dict(), "pair": w.Index}]
    print(f"{int(d.wrong.sum())} confident mistakes, {len(out) // 2} could be paired"); return pd.DataFrame(out)


def write_up(r, feats: dict, v: dict) -> str:
    m = v["m"]; rows = "\n".join(f"{n}: R {m['r_amp'][i]:.2f}, S {m['s_depth'][i]:.2f}, ST {m['st_mv'][i]:+.2f}, T {m['t_mv'][i]:+.2f}" for n, i in rv.L.items())
    summary = dt.windows_request(feats)["input"]
    return (f"QUESTION: {NAMES[r.finding]}?\nTHE MODELS' ANSWER: {'YES, it is present' if r.says else 'NO, it is not present'} (they give a {100 * r.doubt:.1f}% chance that this is wrong)\n"
            f"What doctors look for: {guide()[r.finding]}\n\nMEASUREMENTS\nHeart rate {v['hr']:.0f} per minute, heart axis {v['axis']:.0f} degrees, QRS width {v['qrs']:.0f} ms\nLeads, mV (R = highest, S = deepest point of the QRS):\n{rows}\n\n{summary}")


def question(r) -> dict:
    n = NAMES[r.finding]
    return {"wrong": dt._question("Is the models' answer wrong for this ECG?", *((f"The ECG does not really show {n}: the models said yes by mistake.", f"The ECG shows {n}, as the models say.") if r.says else
                                  (f"The ECG shows signs of {n} that the models missed.", f"The ECG shows no convincing signs of {n}, as the models say.")))}


def result(name: str, d: pd.DataFrame, col: str, send: str):
    w, g = d[d.wrong].set_index("pair"), d[~d.wrong].set_index("pair"); both = w.index.intersection(g.index); w, g = w.loc[both], g.loc[both]
    win = np.where(w[col] > g[col], 1., np.where(w[col] == g[col], .5, 0.)); rng = np.random.default_rng(0); boot = [win[rng.integers(0, len(win), len(win))].mean() for _ in range(4000)]
    print(f"{name:26} pairs {len(both):3} | picks the wrong answer in {win.mean():.0%} of pairs, 95% CI {np.percentile(boot, 2.5):.0%}-{np.percentile(boot, 97.5):.0%} (50% = guessing) | sends to cardiologist: {int(w[send].sum())}/{len(both)} wrong, {int(g[send].sum())}/{len(both)} right")


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--max-cost", type=float, required=True); ap.add_argument("--hermes-pairs", type=int, default=30); ap.add_argument("--show", action="store_true"); a = ap.parse_args()
    out = RESULTS_DIR / "second_look"; out.mkdir(parents=True, exist_ok=True); d = sure_pairs(); db = load_metadata(); feats = pickle.loads((CACHE_DIR / "features_agent1_fold9.pkl").read_bytes())
    ids = sorted(d.ecg_id.unique()); X = {}
    for s in range(0, len(ids), 50):
        X.update({i: np.nan_to_num(x).astype(float) for i, x in zip(ids[s:s + 50], load_hi(db.loc[ids[s:s + 50]]))})
    V = {i: rv.measure(x) for i, x in X.items()}; usable = d.ecg_id.map(lambda i: V[i] is not None and feats[i]["leads"] is not None and feats[i]["morph"] is not None)
    d = d[~d.pair.isin(d.pair[~usable])].reset_index(drop=True); d["text"] = [write_up(r, feats[r.ecg_id], V[r.ecg_id]) for r in d.itertuples()]
    order = np.random.default_rng(3).permutation(d.pair.unique()); mine = d[d.pair.isin(order[:a.hermes_pairs])].sample(frac=1, random_state=3)
    print(f"{d.pair.nunique()} pairs with usable measurements; Hermes gets {mine.pair.nunique()}: {mine[mine.wrong].finding.value_counts().to_dict()}; doubt wrong {d[d.wrong].doubt.mean():.4f}, right {d[~d.wrong].doubt.mean():.4f}")
    if a.show:
        print(d.text.iloc[0]); print(question(d.iloc[0])); return
    d2 = dt.DecisionClient(out / "decision_answers.jsonl", min(.6, a.max_cost), workers=6); rows = list(d.itertuples()); t = time.time()
    d["d2_text"] = [q["wrong"] for q in d2.ask_all(lambda r: {"model": dt.MODEL, "input": r.text, "questions": question(r)}, rows)]
    pic = lambda r: {"model": dt.MODEL, "input": [{"type": "text", "text": r.text + "\n\n" + dt.PICTURE_TEXT}, *[p for p in dt.picture_request(dt.draw_ecg(X[r.ecg_id]))["input"] if p["type"] == "image"]], "questions": question(r)}
    d["d2_picture"] = [q["wrong"] for q in d2.ask_all(pic, rows)]
    d["send_text"], d["send_picture"] = d.d2_text >= .5, d.d2_picture >= .5; d.drop(columns="text").to_csv(out / "decision2.csv", index=False)
    result("Decision 2, numbers", d, "d2_text", "send_text"); result("Decision 2, + picture", d, "d2_picture", "send_picture"); print(f"Decision 2 ${d2.cost:.3f}, {time.time() - t:.0f} s", flush=True)

    workers, pool, lock = [Hermes(out / f"worker_{i}.log") for i in range(5)], Queue(), threading.Lock(); [pool.put(h) for h in workers]
    saved = out / "hermes.json"; old = {q["key"]: q for q in json.loads(saved.read_text(encoding="utf-8"))} if saved.exists() else {}; done = []
    key = lambda r: hashlib.sha256((SYSTEM + json.dumps(rv.TOOL) + r.text).encode()).hexdigest()[:24]                  # same question: use the saved answer

    def look(r):
        if key(r) in old:
            with lock:
                done.append({**old[key(r)], "pair": int(r.pair)})
            return
        if d2.cost + sum(h.total for h in workers) > a.max_cost - .35:                       # up to 5 cases are still running
            return
        h, looked = pool.get(), []; x = X[r.ecg_id]
        def tool(args):
            looked.append(args); return rv.look_again(x, args)
        try:
            text = h.ask(f"look {r.Index}", r.text, system=SYSTEM, tool=tool, schema=rv.TOOL); j = json.loads(text[text.index("{"):text.rindex("}") + 1])
            row = {"key": key(r), "tokens": h.tokens, "cost": h.cost[f"look {r.Index}"], "pair": int(r.pair), "ecg_id": int(r.ecg_id), "finding": r.finding, "says": bool(r.says), "wrong": bool(r.wrong), "chance": float(j["chance_wrong"]), "send": bool(j["send_to_cardiologist"]), "reason": j.get("reason", ""), "looked": looked}
            with lock:
                done.append(row); saved.write_text(json.dumps(done + [q for k, q in old.items() if k not in {z["key"] for z in done}], indent=1), encoding="utf-8")
        except Exception as e:  # noqa: BLE001
            print("failed:", r.ecg_id, r.finding, str(e)[:200], flush=True)
        finally:
            pool.put(h)
    with ThreadPoolExecutor(5) as ex:
        list(ex.map(look, mine.itertuples()))
    h = pd.DataFrame(done); cost = sum(w.total for w in workers); [w.close() for w in workers]
    result("Hermes, measuring again", h, "chance", "send"); same = d[d.pair.isin(h.pair)]
    result("  Decision 2 same pairs", same, "d2_text", "send_text"); result("  + picture, same pairs", same, "d2_picture", "send_picture")
    print("Hermes tokens per case:", pd.DataFrame(list(h.tokens)).mean(numeric_only=True).round().to_dict())
    print(f"Hermes ${cost:.3f} for {len(h)} cases, {np.mean([len(q) for q in h.looked]):.1f} measurements each. Total ${cost + d2.cost:.3f}")


if __name__ == "__main__":
    main()
