"""ECG Guardian agent, built on ECGFounder: reads an ECG with tools, asks when in doubt, learns from the answers.

  build                      train the agent's models on folds 1-6 (version 0)
  learn                      fold 7 arrives. 1) The AI answers alone, without seeing any answer. 2) The
                             cardiologist's answers are shown: its mistakes appear. 3) It retrains with them.
                             The new version is kept only if it is better on fold 8.
                             --reveal all (default): every answer is shown, so it also learns from the mistakes
                             it was sure about. --reveal asked: only the answers to its own questions.
  (run and eval also need scripts/run_student.py: our CNN answers first, ECGFounder checks it)
  run --ecg 303              read one ECG and show every step (--policy gemini | rule | agree)
  eval --n 60                compare the policies on the same random fold-9 ECGs

Usage:  uv run python scripts/run_agent.py build     (needs the cache of run_ecgfounder.py and run_boosting.py)
Output: results/agent/ (traces.jsonl, eval.csv, eval_per_ecg.csv, learning.json); models in ECG_CACHE_DIR/agent.
"gemini" sends measurements and probabilities to Google's API: no name, no ECG number, no true answer.
Fold 10 is refused. Student project, not a medical device.
"""

import argparse
import json
import pickle
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from ecg_guardian.agent import brain as B  # noqa: E402
from ecg_guardian.agent.findings import KEYS, NAMES, labels  # noqa: E402
from ecg_guardian.agent.harness import Case, describe, run, run_with, save_trace, simulated_cardiologist  # noqa: E402
from ecg_guardian.agent.ingest import Student  # noqa: E402
from ecg_guardian.agent.memory import Memory  # noqa: E402
from ecg_guardian.agent.policies import AgreePolicy, GeminiPolicy, RulePolicy  # noqa: E402
from ecg_guardian.config import CACHE_DIR, RESULTS_DIR  # noqa: E402
from ecg_guardian.signals import load_lo_all  # noqa: E402
from ecg_guardian.labels import assert_patient_disjoint, load_metadata  # noqa: E402

OUT = RESULTS_DIR / "agent"
MEMORY = B.AGENT_DIR / "memory.jsonl"
POLICIES = {"rule": RulePolicy, "agree": AgreePolicy, "gemini": GeminiPolicy}


class Data:
    """ECGFounder's numbers, the measurements and the answers for folds 1-9."""
    def __init__(self):
        db = load_metadata(); assert_patient_disjoint(db)
        self.x_lo, self.row = load_lo_all(db), {int(i): n for n, i in enumerate(db.index)}
        self.student = None
        self.db = db[db.strat_fold <= 9].sort_index()
        z = np.load(CACHE_DIR / "ecgfounder_folds1-9.npz")
        assert np.array_equal(z["ecg_id"], self.db.index.values)
        self.feat, self.fold = z["feat"], self.db.strat_fold.values
        self.Y = np.array([labels(c) for c in self.db.scp_codes])
        self.pos = {int(i): n for n, i in enumerate(self.db.index)}
        self._m = {}

    def measures(self, ecg_id) -> dict:
        from run_boosting import FEATURES_VERSION, to_row
        tag = "9" if self.db.strat_fold[ecg_id] == 9 else "1_8"
        if tag not in self._m:       # safe: written only by run_boosting.py on this machine
            self._m[tag] = pickle.loads((CACHE_DIR / f"features_{FEATURES_VERSION}_fold{tag}.pkl").read_bytes())
        return to_row(self._m[tag][ecg_id])

    def load_student(self):
        """Our CNN gives the first answer (scripts/run_student.py must have run once)."""
        from run_cnn import ECGResNet
        self.student = Student(ECGResNet(len(KEYS)))
        return self

    def case(self, ecg_id, brain, memory) -> Case:
        if ecg_id not in self.pos:
            raise SystemExit(f"ECG {ecg_id} is unknown, or in fold 10 (sealed for the final test)")
        first = self.student(self.x_lo[self.row[ecg_id]]) if self.student else None
        return Case(ecg_id, self.feat[self.pos[ecg_id]], self.measures(ecg_id), brain, memory, first)


def build(d: Data):
    from run_boosting import MODELS
    base, gate = d.fold <= max(B.BASE_FOLDS), d.fold == B.GATE_FOLD
    heads = B.fit_heads(d.feat[base], d.Y[base])
    X = np.array([list(d.measures(i).values()) for i in d.db.index[base]])
    xgb = []
    for j in range(len(KEYS)):
        ok = ~np.isnan(d.Y[base][:, j])
        xgb.append(MODELS["xgb"][1]().fit(X[ok], d.Y[base][ok, j].astype(int)))
    P = B.predict(heads, d.feat[gate])
    b = B.Brain(heads, xgb, B.choose_doubt_cutoff(P, d.Y[gate])); b.save()
    print(f"version 0 | trained on {base.sum()} ECGs | doubt cut-off {b.cutoff:.3f} | fold-8 AUROC {B.macro_auroc(P, d.Y[gate]):.4f}")


def learn(d: Data, reveal: str):
    b = B.Brain.load(0); MEMORY.unlink(missing_ok=True); mem = Memory(MEMORY)
    ids = [int(i) for i in d.db.index[d.fold == B.STREAM_FOLD]]
    for i in ids:
        run_with(d.case(i, b, mem), RulePolicy(), simulated_cardiologist(d.Y[d.pos[i]]))
    asked = {r["ecg_id"] for r in mem.rows}; at = {i: n for n, i in enumerate(ids)}
    # 1. the AI's answers, given before any label is read
    P_blind = B.predict(b.heads, d.feat[[d.pos[i] for i in ids]])
    # 2. the cardiologist's answers are shown
    Y_true = d.Y[[d.pos[i] for i in ids]]
    wrong = ~np.isnan(Y_true) & ((P_blind > 0.5) != (Y_true == 1)); sure = B.doubt(P_blind) < b.cutoff
    if reveal == "all":
        Y_new = Y_true
    else:
        Y_new = np.full((len(ids), len(KEYS)), np.nan)
        for r in mem.rows:
            if r["answer"] != "unsure":
                Y_new[at[r["ecg_id"]], KEYS.index(r["finding"])] = r["answer"] == "yes"
    # 3. retrain
    base, gate, exam = d.fold <= max(B.BASE_FOLDS), d.fold == B.GATE_FOLD, d.fold == B.EXAM_FOLD
    new, info = B.learn(b, d.feat[base], d.Y[base], d.feat[[d.pos[i] for i in ids]], Y_new, d.feat[gate], d.Y[gate])
    exam_auc = lambda br: B.macro_auroc(B.predict(br.heads, d.feat[exam]), d.Y[exam])  # noqa: E731
    info |= {"reveal": reveal, "blind_mistakes": int(wrong.sum()), "blind_mistakes_while_sure": int((wrong & sure).sum()),
             "new_ecgs": len(ids), "ecgs_with_a_question": len(asked), "exam_auroc_before": exam_auc(b)}
    if new:
        new.save(); info["exam_auroc_after"] = exam_auc(new)
    OUT.mkdir(parents=True, exist_ok=True); (OUT / f"learning_{reveal}.json").write_text(json.dumps(info, indent=1))
    print(json.dumps(info, indent=1))


def show(d: Data, ecg_id: int, policy: str):
    b = B.Brain.load(); case = d.case(ecg_id, b, Memory(MEMORY, read_only=True))
    doctor = simulated_cardiologist(d.Y[d.pos[ecg_id]])
    loop = run(case, POLICIES[policy]()); e = next(loop)
    while e["type"] != "report":
        if e["type"] == "question":
            a = doctor(e["finding"]); print(f"  ❓ {e['text']}\n     why: {e['reason']}\n     cardiologist: {a}"); e = loop.send(a); continue
        text = json.dumps(e["result"])
        print(f"  {e['step']:>2}. {e['tool']} {json.dumps(e['args'])[:150]}\n      -> {text[:260]}{'…' if len(text) > 260 else ''}")
        e = next(loop)
    save_trace(case, policy, OUT / "traces.jsonl")
    truth = [NAMES[k] for k, v in zip(KEYS, d.Y[d.pos[ecg_id]]) if v == 1]
    print(f"\nREPORT: {describe(case.report)}\n{case.report['explanation']}\nPTB-XL: {', '.join(truth) or 'none of the 17 findings'}")


def evaluate(d: Data, n: int, seed: int = 0):
    b = B.Brain.load(); mem = Memory(MEMORY, read_only=True)
    ids = [int(i) for i in np.random.default_rng(seed).choice(d.db.index[d.fold == B.EXAM_FOLD], n, replace=False)]
    d.measures(ids[0])                                           # load once, before the threads start
    rows, tokens = [], [0, 0]

    def one(job):
        name, i = job; policy, case, y = POLICIES[name](), d.case(i, b, mem), d.Y[d.pos[i]]
        try:
            r = run_with(case, policy, simulated_cardiologist(y))
        except Exception as e:
            return {"policy": name, "ecg_id": i, "failed": f"{type(e).__name__}: {str(e)[:150]}"}, None, [0, 0]
        known = ~np.isnan(y); says = np.isin(KEYS, r["present"]); wrong = known & (says != (y == 1))
        return {"policy": name, "ecg_id": i, "failed": "", "questions": r["questions"], "refer": r["refer"], "steps": len(case.trace),
                "mistake": bool(wrong.any()) and not r["refer"], "missed": bool((wrong & (y == 1)).any()) and not r["refer"],
                "settled_alone": sum(k not in case.answers for k in case.doubtful()) if not r["refer"] else 0,
                "corrected": len(r["corrected_by_harness"])}, case, getattr(policy, "tokens", [0, 0])

    with ThreadPoolExecutor(12) as ex:
        for row, case, tok in ex.map(one, [(p, i) for p in POLICIES for i in ids]):
            rows.append(row); tokens = [a + t for a, t in zip(tokens, tok)]
            if case and row["policy"] == "gemini":
                save_trace(case, "gemini", OUT / f"eval_traces_v{b.version}.jsonl")
    per = pd.DataFrame(rows); OUT.mkdir(parents=True, exist_ok=True); per.to_csv(OUT / "eval_per_ecg.csv", index=False)
    done = per[per.failed == ""]
    t = done.groupby("policy", sort=False).agg(ecgs=("ecg_id", "size"), questions_per_ecg=("questions", "mean"), referred=("refer", "mean"),
                                   mistake=("mistake", "mean"), missed=("missed", "mean"), settled_alone=("settled_alone", "mean"),
                                   corrected=("corrected", "sum"), steps=("steps", "mean"))
    t.to_csv(OUT / "eval.csv"); pd.set_option("display.width", 200); pd.set_option("display.max_columns", 20)
    print(f"brain version {b.version}, {n} random fold-9 ECGs\n{t.astype(float).round(3).to_string()}")
    print(f"failed runs: {(per.failed != '').sum()} | Gemini tokens in/out: {tokens}")
    for f in per[per.failed != ""].failed.unique()[:3]: print("  ", f)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("command", choices=["build", "learn", "run", "eval"])
    ap.add_argument("--ecg", type=int); ap.add_argument("--policy", choices=list(POLICIES), default="gemini"); ap.add_argument("--n", type=int, default=60)
    ap.add_argument("--reveal", choices=["all", "asked"], default="all")
    a = ap.parse_args(); data = Data()
    if a.command == "build": build(data)
    elif a.command == "learn": learn(data, a.reveal)
    elif a.command == "eval": evaluate(data.load_student(), a.n)
    else: show(data.load_student(), a.ecg or ap.error("run needs --ecg"), a.policy)
