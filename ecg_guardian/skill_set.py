"""Hermes keeps a SET of small skills per disease and corrects it from results.

One skill = one narrow question with short guidance. Decision 2 answers every skill separately for every patient; it never sees
our models or the label. Code learns one weight per skill and joins them with our probability (ECGFounder + XGBoost).
After each round Hermes hears what every skill added, code drops the ones that do not help, and Hermes writes new ones.
Learning: all unclear fold 8 patients, always scored with weights learned on other patients. Fold 9: one check at the end.
"""
import json
import re

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold

from . import doctor
from .agent_findings import NAMES
from .combine import log_odds
from .decision_tools import MODEL
from .rules import auc, nll
from .skill_loop import facts
from .skill_team import examples, summary

FIRST, LATER, MOST, WORDS = 5, 3, 8, 90       # new skills in round 1, in later rounds, largest set, words of guidance

SYSTEM = """You are the ECG doctor. For one disease you keep a set of SMALL skills. Each skill is one narrow question that a fast reader answers for every patient whose ECG our two trained models could not settle.
The reader answers each skill separately with a probability. Code gives every skill a weight and joins them with our models' probability. The reader does not see our models.
Goal: together the skills must notice what our models miss.

A good set:
- Every skill looks at something DIFFERENT: one main sign, one lookalike disease, one reason the sign could be false, one hidden form of the disease, and so on. Two skills that read the same values are a waste.
- A skill may point away from the disease (a lookalike); code gives it a negative weight.
- Use medical knowledge and round, known limits. Do not fit limits to the few patients you see: they will not hold for new patients.
- Use only values the reader receives, under the same names. It cannot calculate; it can compare a value with a limit and look at the pattern across leads. Never mention our models or their probability.
- Guidance: at most 80 words, and say what a borderline case looks like.

After each round you hear what every skill added. Correct yourself: learn why a skill failed, replace it with a different idea, and aim at the patients that are still wrong.

Think first, then answer in exactly this form:
lesson: <what you learned from the results and what you change, in one or two sentences>
```json
[{"name": "short-name", "question": "one yes/no question about this patient", "guidance": "...", "yes": "what a clear yes looks like", "no": "what a clear no looks like"}]
```"""


def read_skills(text: str, taken: set, most: int) -> tuple[str, list[dict], list[str]]:
    """(lesson, usable skills, problems)."""
    m = re.search(r"```(?:json)?\s*\n(.*?)\n```", text, re.S)
    try:
        items = json.loads(m.group(1)) if m else None
    except json.JSONDecodeError as e:
        return "", [], [f"the JSON is broken: {e}"]
    if not isinstance(items, list):
        return "", [], ["I found no ```json block with a list of skills"]
    good, bad = [], []
    for s in items:
        if not isinstance(s, dict) or any(not isinstance(s.get(k), str) or not s[k].strip() for k in ("name", "question", "guidance", "yes", "no")):
            bad.append("a skill misses name, question, guidance, yes or no"); continue
        s = {k: s[k].strip() for k in ("name", "question", "guidance", "yes", "no")}; s["name"] = re.sub(r"[^a-z0-9]+", "-", s["name"].lower()).strip("-")[:40]
        if s["name"] in taken or any(s["name"] == g["name"] for g in good):
            bad.append(f"the name {s['name']} was already used")
        elif len(s["guidance"].split()) > WORDS:
            bad.append(f"{s['name']}: the guidance is longer than 80 words")
        elif re.search(r"ecgfounder|xgboost|our (models|probability)", " ".join(s.values()), re.I):
            bad.append(f"{s['name']}: mentions our models, which the reader does not see")
        else:
            good.append(s)
    lesson = re.search(r"lesson:\s*(.+?)(?=\n```|\Z)", text, re.S)
    return lesson.group(1).strip() if lesson else "", good[:most], bad


def request(skills: list[dict], patient: str) -> dict:
    return {"model": MODEL, "input": f"PATIENT\n{patient}", "questions": {s["name"]: {"type": "noul", "instructions": f"{s['guidance']}\n\n{s['question']}",
            "criteria": {"true_description": s["yes"], "false_description": s["no"]}} for s in skills}}


def fit_predict(base, X, y, base_new, X_new) -> np.ndarray:
    """Log-odds for new patients. Our probability keeps its weight; skill weights are pulled towards zero, so a useless skill does little harm."""
    X, X_new = np.asarray(X, float).reshape(len(y), -1), np.asarray(X_new, float).reshape(len(base_new), -1)
    mu, sd = X.mean(0), X.std(0) + 1e-6; pack = lambda b, x: np.column_stack([10 * np.asarray(b), (x - mu) / sd])
    return LogisticRegression(C=.1, max_iter=500).fit(pack(base, X), y).decision_function(pack(base_new, X_new))


def cross(d, X, use_base: bool = True) -> np.ndarray:
    """Every patient scored with weights learned on other patients."""
    y, b, z = d.y.values, d.base.values * use_base, np.zeros(len(d))
    for tr, te in GroupKFold(5).split(d, groups=d.patient):
        z[te] = fit_predict(b[tr], X[tr], y[tr], b[te], X[te])
    return z


def error(d, answers: dict, names: list[str]) -> float:
    return float(nll(d.y.values, cross(d, np.column_stack([answers[n] for n in names]) if names else np.zeros((len(d), 0)))).mean())


def prune(d, answers: dict, names: list[str]) -> list[str]:
    """Drop the skill that hurts most, again and again, until every remaining one helps."""
    names = list(names)
    while names:
        now = error(d, answers, names); without = {n: error(d, answers, [m for m in names if m != n]) for n in names}; worst = min(without, key=without.get)
        if without[worst] > now and len(names) <= MOST:
            break
        names.remove(worst)
    return names


def versus(patient, y, za, zb, boots: int = 2000) -> dict:
    gain = nll(y, za) - nll(y, zb); _, q = np.unique(patient, return_inverse=True); s, c = np.bincount(q, gain), np.bincount(q)
    k = np.random.default_rng(0).integers(0, len(c), (boots, len(c))); g = s[k].sum(1) / c[k].sum(1)
    return {"auroc_old": auc(y, za), "auroc_new": auc(y, zb), "gain": float(gain.mean()), "lo": float(np.percentile(g, 2.5)), "hi": float(np.percentile(g, 97.5)), "better_in": float((g > 0).mean())}


def improve(finding: str, d, similar: dict, judge, hermes, say, rounds: int, may_go=lambda: True) -> dict:
    """d: repaired fold 8 rows. judge(requests, tick) -> list of {skill: probability}. hermes(round, message) -> text."""
    d = d.reset_index(drop=True); y = d.y.values; text = [facts(r, finding, similar[int(r.ecg_id)], scores=False) for r in d.itertuples()]
    none = np.zeros((len(d), 0)); ours = cross(d, none); e0 = error(d, {}, []); answers, skills, batches, kept, history, note, seen, sets = {}, {}, [], [], [], "", set(), []
    say(finding, "start", goal="set", name=NAMES[finding], learn=len(d), learn_present=int(y.sum()), test=0, test_present=0, base=auc(y, ours), rounds=rounds)
    for k in range(1, rounds + 1):
        if k > 1 and not may_go():
            say(finding, "note", text="Stopping here to stay within the cost limit"); break
        z = cross(d, np.column_stack([answers[n] for n in kept])) if kept else ours; p = 1 / (1 + np.exp(-z)); show = examples(d.assign(prob=p), p, seen)
        cases = "\n\n".join(f"cardiologist: {'PRESENT' if y[j] else 'ABSENT'} | now predicted {100 * p[j]:.0f}%" + "".join(f" | {n}: {100 / (1 + np.exp(-answers[n][j])):.0f}%" for n in kept) + f"\n{text[j]}" for j in show)
        say(finding, "asking", round=k, cases=[{"ecg_id": int(d.ecg_id[j]), "ours": float(p[j]), "present": bool(y[j]), "ok": bool((p[j] >= .5) == (y[j] == 1))} for j in show])
        want = FIRST if k == 1 else LATER; current = "\n".join(json.dumps(skills[n]) for n in kept) or "none yet"
        msg = (f"Round {k}. Disease: {NAMES[finding]}. Write {want} new skills.\n\n{note}CURRENT SET\n{current}\n\nDOCTOR GUIDE\n{doctor.guide()[finding]}\n\n"
               f"SUMMARY OF ALL {len(d)} LEARNING PATIENTS (background only, do not copy these numbers as limits)\n{summary(d, finding, similar)}\n\nPATIENTS STILL PREDICTED WRONG, AND SOME RIGHT ONES\n\n{cases}")
        lesson, new, bad = read_skills(hermes(k, msg), set(skills), want)
        if not new:
            lesson, new, bad = read_skills(hermes(k, f"I could not use that answer: {'; '.join(bad)}. Send the skills again in the required form."), set(skills), want)
        if not new:
            say(finding, "failed", round=k, why="; ".join(bad)); history.append({"round": k, "failed": bad}); continue
        say(finding, "judging", label="version: " + ", ".join(s["name"] for s in new), version=k, where="learn", n=len(d))
        got = judge([request(new, t) for t in text], lambda n: say(finding, "progress", done=n, n=len(d))); batches.append(new); before, old = list(kept), error(d, answers, kept)
        for s in new:
            skills[s["name"]] = {**s, "round": k}; answers[s["name"]] = log_odds(np.array([g[s["name"]] for g in got], float))
        pool = kept + [s["name"] for s in new]; kept = prune(d, answers, pool)
        if error(d, answers, kept) > old:                                                  # never go back
            kept = before
        full = error(d, answers, kept); table = []
        for n in pool:
            alone = auc(y, answers[n]); add = error(d, answers, [m for m in kept if m != n]) - full if n in kept else full - error(d, answers, kept + [n])
            table.append({"name": n, "question": skills[n]["question"], "guidance": skills[n]["guidance"], "alone": alone, "adds": add, "kept": n in kept, "new": skills[n]["round"] == k})
        r = versus(d.patient, y, ours, cross(d, np.column_stack([answers[n] for n in kept])) if kept else ours); sets.append(list(kept))
        say(finding, "set", round=k, lesson=lesson, skills=table, **r); history.append({"round": k, "lesson": lesson, "skills": table, "kept": list(kept), **r})
        note = (f"RESULTS OF ROUND {k} (error x1000; our models alone {1000 * e0:.1f}, with the current set {1000 * full:.1f}, lower is better)\n"
                + "\n".join(f"- {t['name']}: {'KEPT' if t['kept'] else 'DROPPED'}, separates patients alone {t['alone']:.2f} (0.5 = guessing, below 0.5 = points away), adds {1000 * t['adds']:+.1f}. Question: {t['question']}" for t in table) + "\n\n")
    return {"finding": finding, "history": history, "sets": sets, "skills": skills, "batches": batches, "kept": kept, "answers": answers}


def final_check(finding, r, d8, d9, similar, judge, say) -> dict:
    """Fold 9, once: our models alone, + the first set (before any correction), + the corrected set."""
    d8, d9 = d8.reset_index(drop=True), d9.reset_index(drop=True); y = d9.y.values; text = [facts(q, finding, similar[int(q.ecg_id)], scores=False) for q in d9.itertuples()]; answers = {}
    first = [s["name"] for s in r["batches"][0]] if r["batches"] else []; say(finding, "final_start", version=len(r["sets"]), n=len(d9), present=int(y.sum()))
    for batch in r["batches"]:                                                             # the same questions together as in learning
        if {s["name"] for s in batch} & {*first, *r["kept"]}:
            got = judge([request(batch, t) for t in text], lambda n: say(finding, "progress", done=n, n=len(d9)))
            answers |= {s["name"]: log_odds(np.array([g[s["name"]] for g in got], float)) for s in batch}
    X = lambda src, names, n: np.column_stack([src[m] for m in names]) if names else np.zeros((n, 0))
    z = lambda names, base=True: fit_predict(d8.base.values * base, X(r["answers"], names, len(d8)), d8.y.values, d9.base.values * base, X(answers, names, len(d9)))
    out = {"n": len(d9), "present": int(y.sum()), "ours": auc(y, z([])), "rows": {}}
    for name, names in (("First skills, uncorrected", first), ("After self-correction", r["kept"])):
        out["rows"][name] = {"skills": names, "alone": auc(y, z(names, False)) if names else .5, "together": versus(d9.patient, y, z([]), z(names))}
    out["corrected_vs_first"] = versus(d9.patient, y, z(first), z(r["kept"])); out["each_alone"] = {n: auc(y, a) for n, a in answers.items()}
    say(finding, "team_final", version=len(r["sets"]), kept=bool(r["kept"]), **out); return out
