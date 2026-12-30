"""Two follow-ups. 1) Does Hermes repair a note when the checker complains? Errors are planted, so we know what must change.
2) Does the kept rule (age for ST depression) hold on fold 9? The weight is learned on fold 8 only.
Usage: .venv/Scripts/python.exe scripts/check_loops.py fix|age
"""
import json, pickle, sys  # noqa: E401
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from ecg_guardian import explain as ex, rules  # noqa: E402
from ecg_guardian.agent_findings import label  # noqa: E402
from ecg_guardian.combine import log_odds  # noqa: E402
from ecg_guardian.config import RESULTS_DIR  # noqa: E402
from ecg_guardian.labels import load_metadata  # noqa: E402

OUT = RESULTS_DIR / "loops"
if sys.argv[1] == "fix":
    from ecg_guardian.decision_tools import DecisionClient
    from ecg_guardian.hermes import Hermes
    rows = sorted(map(json.loads, (OUT / "notes.jsonl").read_text(encoding="utf-8").splitlines()), key=lambda r: len(r["prob"]))[:4]; d2 = DecisionClient(OUT / "decision_answers.jsonl", .02)

    def work(job):
        n, r = job; kind = ["invented", "flipped", "hidden", "number"][n]; f = next(iter(r["prob"])); good = r["notes"][f]; facts = r["evidence"][f]
        bad = {**good, "for": good["for"] + " The heart rate is 137."} if kind == "number" else ex.plant(good, kind, r["prob"][f], n)
        look = lambda note: ex.check_numbers(note, facts, f) + [ex.QUESTIONS[k][3] for k, p in d2.ask(ex.check_request(note, facts)).items() if p >= .5]
        found = look(bad); h = Hermes(OUT / f"worker_fix_{n}.log")
        try:
            text = h.ask("fix", "\n\n".join(r["evidence"].values()) + "\n\nYour earlier answer:\n" + json.dumps({**r["notes"], f: bad}) +
                         f"\n\nA checker found possible problems:\n- {f}: {'; '.join(found)}\nCompare each one with the evidence. Fix what is wrong, keep what is right, and send the complete JSON again.", system=ex.SYSTEM)
        finally:
            h.close()
        fixed = ex.parse(text, list(r["prob"]))[f]; return kind, r["ecg_id"], f, found, bad, fixed, look(fixed), h.total
    with ThreadPoolExecutor(4) as pool:
        res = list(pool.map(work, enumerate(rows)))
    for kind, i, f, found, bad, fixed, left, cost in res:
        print(f"\n{kind} (ECG {i} {f}): checker said {found}; after fixing: {left or 'no problems'}  ${cost:.3f}\n  BROKEN {bad}\n  FIXED  {fixed}")
    print(f"total ${sum(r[-1] for r in res):.3f}")
else:
    db = load_metadata(); a = rules.load_cases(); a = a[a.finding == "std"]; b = pd.read_csv(RESULTS_DIR / "combined/fold9_probs.csv"); b = b[b.finding == "std"].reset_index(drop=True)
    age = lambda ids: np.minimum(db.loc[ids, "age"].values.astype(float), 90); y = np.array([label(c, "std") for c in db.loc[b.ecg_id, "scp_codes"]]); z = log_odds(b.combined.values)
    m, s = age(a.ecg_id).mean(), age(a.ecg_id).std(); A, B = (age(a.ecg_id) - m) / s, (age(b.ecg_id) - m) / s
    now = LogisticRegression(C=1.0).fit(a.base.values[:, None], a.y).decision_function(z[:, None]); model = LogisticRegression(C=1.0).fit(np.column_stack([a.base, A]), a.y); new = model.decision_function(np.column_stack([z, B]))
    _, q = np.unique(db.loc[b.ecg_id, "patient_id"], return_inverse=True); where = [np.flatnonzero(q == k) for k in range(q.max() + 1)]; rng = np.random.default_rng(0); gain = rules.nll(y, now) - rules.nll(y, new)
    boots = [np.concatenate([where[k] for k in rng.integers(0, len(where), len(where))]) for _ in range(1000)]
    print(f"\nAGE for ST depression, fold 9: {len(y)} cases, {int(y.sum())} present, weight {model.coef_[0, 1]:+.2f} per {s:.0f} years; mean age present {age(b.ecg_id)[y == 1].mean():.0f}, absent {age(b.ecg_id)[y == 0].mean():.0f}")
    print(f"AUROC {rules.auc(y, now):.3f} -> {rules.auc(y, new):.3f}, change {np.percentile([rules.auc(y[k], new[k]) - rules.auc(y[k], now[k]) for k in boots], [2.5, 97.5]).round(3)}; error drop {gain.mean():+.4f} {np.percentile([gain[k].mean() for k in boots], [2.5, 97.5]).round(4)}")
