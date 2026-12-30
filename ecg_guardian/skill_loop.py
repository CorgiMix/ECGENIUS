"""The skill loop: Hermes improves a skill from real mistakes, Decision 2 applies it to many patients, code decides.

One round for one disease:
  1. Decision 2 judges every 'learn' patient with the current skill.
  2. Hermes sees mistakes and correct cases with the cardiologist's answer and changes ONE thing in the skill.
  3. Old and new skill are compared on 'test' patients that Hermes never sees.
  4. The new skill is kept only if it is probably better. Hermes hears the result either way.
Labels go to Hermes (learn patients only) and to the scorer. They never go to Decision 2.
"""
import json
import math
import re
import threading
import time
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression

from .agent_findings import NAMES
from .combine import log_odds
from .config import LEADS
from .decision_tools import MODEL
from .explain import in_words
from .focused import level
from .rules import auc, nll

KEEP_AT = 0.90                     # keep a new skill when it is better in at least 90% of the resamples; fixed before the first run
MAX_WORDS = 320
# value name in the skill: (plain name, limit, size of one step)
FACTS = {
    "isch": {"st_dep_n": ("leads with low ST", 1.5, 1), "t_inv_n": ("leads with upside-down T waves", 1.5, 1), "st_min": ("lowest ST level, mV", -.05, .025),
             "qrs_ms": ("QRS width, ms", 120, 8), "sokolow": ("QRS voltage, mV", 3.5, .4), "hr": ("heart rate", 100, 10)},
    "asmi": {"as_q": ("leads V1-V3 with clear Q waves", 1.5, 1), "r_v2v3": ("R wave height V2 plus V3, mV", .7, .25), "ant_q": ("leads V3-V4 with clear Q waves", .5, 1),
             "qrs_ms": ("QRS width, ms", 120, 8), "sokolow": ("QRS voltage, mV", 3.5, .4), "axis_deg": ("heart axis, degrees", -45, 10)},
    "lafb": {"axis_deg": ("heart axis, degrees", -45, 10), "qrs_ms": ("QRS width, ms", 120, 8), "v1_net": ("net QRS direction in V1", 0, .25),
             "i_initial": ("start of QRS in lead I, mV (negative = small q)", -.04, .03), "inf_q": ("inferior leads with clear Q waves", 1.5, 1)},
}
PER_LEAD = {"isch": ("ST", "T"), "asmi": ("R", "Q"), "lafb": ("R", "S")}
SHOW = {"isch": ("I", "II", "aVL", "V2", "V3", "V4", "V5", "V6"), "asmi": ("V1", "V2", "V3", "V4"), "lafb": ("I", "aVL", "II", "III", "aVF")}
assert all(lead in LEADS for s in SHOW.values() for lead in s)


class Events:
    """Everything that happens, one JSON per line, for the live page and as the record of the run."""

    def __init__(self, path: Path, keep: bool = False):
        path.parent.mkdir(parents=True, exist_ok=True); last = json.loads(path.read_text(encoding="utf-8").splitlines()[-1])["t"] if keep else 0.0
        self.f = path.open("a" if keep else "w", encoding="utf-8"); self.lock, self.t0 = threading.Lock(), time.time() - last

    def __call__(self, disease: str, kind: str, **data):
        with self.lock:
            self.f.write(json.dumps({"t": round(time.time() - self.t0, 2), "disease": disease, "kind": kind, **data}, default=float) + "\n"); self.f.flush()


def facts(r, finding: str, similar: int, scores: bool = True) -> str:
    """One patient in words and numbers. r: a row of rules.load_cases(). Never contains the label."""
    say = lambda x: f"{round(float(x), 2):g}" if math.isfinite(x) else "not measurable"
    a, b = r.ecgfounder, r.xgboost
    who = "about the same" if abs(a - b) < .10 else f"{'ECGFounder' if a > b else 'XGBoost'} is {'much ' if abs(a - b) > .30 else ''}higher"
    out = [f"probability: {100 * r.prob:.0f}% ({in_words(r.prob)})", f"ecgfounder: {100 * a:.0f}%", f"xgboost: {100 * b:.0f}%", f"models compared: {who}"] if scores else []
    for key, (name, limit, step) in FACTS[finding].items():
        x = getattr(r, key); out.append(f"{key} ({name}): {say(x)}" + (f", {level(x, limit, step)} of {limit:g}" if math.isfinite(x) else ""))
    for k in PER_LEAD[finding]:
        out.append(f"{ {'ST': 'ST level', 'T': 'T wave height', 'R': 'R wave height', 'S': 'S wave depth', 'Q': 'Q wave depth'}[k]} by lead, mV: " + ", ".join(f"{lead} {say(getattr(r, f'{k}_{lead}'))}" for lead in SHOW[finding]))
    return "\n".join([*out, f"age: {r.age:.0f}, {'woman' if r.female else 'man'}", f"similar past ECGs: {similar} of 50 had it"])


def body_of(skill: str) -> str:
    return re.sub(r"\A---.*?---\s*", "", skill, flags=re.S).strip()


def judge_request(skill: str, patient: str, finding: str) -> dict:
    return {"model": MODEL, "input": f"INSTRUCTIONS FOR READING\n{body_of(skill)}\n\nPATIENT\n{patient}",
            "questions": {finding: {"type": "noul", "instructions": f"Following the instructions, would a cardiologist report {NAMES[finding]} for this patient?",
                                    "criteria": {"true_description": "The instructions, applied to this patient's values, point to the finding.",
                                                 "false_description": "The instructions, applied to this patient's values, point away from the finding."}}}}


SYSTEM = """You are the ECG doctor who keeps one skill file per disease. A fast reader applies your skill to every patient whose ECG our models could not settle.
Improve the skill from experience. You see patients with the cardiologist's answer: some the reader got wrong with your skill, some it got right.

Rules:
- Change ONE thing per round: add, sharpen or remove one piece of guidance. Keep the rest word for word.
- Look for a pattern that several patients share. Check that it does not break the cases that were right. Never write about a single patient.
- The skill may only use values the reader receives, under the same names. The reader cannot calculate; it can compare a value with a limit you give.
- Useful guidance says when to trust ECGFounder or XGBoost, which signs are misleading, and what to do with borderline values.
- Short and concrete. The whole skill has at most 300 words. Keep the header between the --- lines unchanged.
- After each round you hear whether the new version did better on patients you have never seen. If it was rejected, the old version is back: try a different idea.

Answer in exactly this form:
idea: <the pattern you saw and what you change, in one or two sentences>
```markdown
<the complete new skill file>
```"""


def read_answer(text: str, old: str) -> tuple[str, str]:
    """(idea, new skill); ValueError with a message Hermes can act on."""
    m = re.search(r"```(?:markdown|md)?\s*\n(.*?)\n```", text, re.S)
    if not m:
        raise ValueError("I found no ```markdown block with the complete skill")
    new, head = m.group(1).strip() + "\n", re.match(r"\A---.*?---", old, re.S).group(0)
    if not new.startswith("---"):
        new = head + "\n\n" + new
    if re.match(r"\A---.*?---", new, re.S) is None or re.match(r"\A---.*?---", new, re.S).group(0) != head:
        raise ValueError("the header between the --- lines must stay unchanged")
    if len(body_of(new).split()) > MAX_WORDS:
        raise ValueError(f"the skill has {len(body_of(new).split())} words; at most 300")
    if body_of(new) == body_of(old):
        raise ValueError("the skill did not change")
    i = re.search(r"idea:\s*(.+?)(?=\n```|\Z)", text, re.S)
    return (i.group(1).strip() if i else "(no idea given)"), new


def examples(d, p: np.ndarray, seen: set, wrong: int = 10, right: int = 6) -> list[tuple[int, str]]:
    """Positions of the worst mistakes and of clearly correct cases, half with and half without the disease; new ones each round."""
    y, out = d.y.values, []
    miss = np.where(y == 1, 1 - p, p)
    for v in (1, 0):
        k = np.array([j for j in np.argsort(-miss, kind="stable") if y[j] == v and d.ecg_id.iloc[j] not in seen])
        out += [(int(j), "WRONG") for j in k[:wrong // 2] if miss[j] >= .5]
        good = [int(j) for j in k[::-1] if miss[j] < .5]; out += [(j, "right") for j in good[:: max(len(good) // (right // 2), 1)][:right // 2]]
    seen |= {int(d.ecg_id.iloc[j]) for j, _ in out}
    return out


class Scale:
    """Turns raw answers into honest probabilities; learned on the learn patients."""

    def __init__(self, columns: list[np.ndarray], y):
        self.m = LogisticRegression(C=1.0).fit(np.column_stack(columns), y)

    def __call__(self, columns):
        return self.m.decision_function(np.column_stack(columns))


def paired(learn, test, a, b, boots: int = 2000) -> dict:
    """a, b = (columns on learn, columns on test). Weights come from learn; both are measured on the same test patients."""
    y, yt = learn.y.values, test.y.values; za, zb = (Scale(l, y)(t) for l, t in (a, b)); gain = nll(yt, za) - nll(yt, zb)
    _, q = np.unique(test.patient, return_inverse=True); s, c = np.bincount(q, gain), np.bincount(q); pick = np.random.default_rng(0).integers(0, len(c), (boots, len(c))); g = s[pick].sum(1) / c[pick].sum(1)
    return {"auroc_old": auc(yt, za), "auroc_new": auc(yt, zb), "error_old": nll(yt, za).mean(), "error_new": nll(yt, zb).mean(), "gain": gain.mean(),
            "lo": np.percentile(g, 2.5), "hi": np.percentile(g, 97.5), "better_in": float((g > 0).mean())}


def compare(learn, test, old, new) -> dict:
    """old, new = raw answers with that skill (on learn, on test)."""
    return paired(learn, test, *(([log_odds(l)], [log_odds(t)]) for l, t in (old, new)))


def adds(learn, test, answers) -> dict:
    """Is our probability better with the skill's answers added to it?"""
    return paired(learn, test, ([learn.base.values], [test.base.values]), ([learn.base.values, log_odds(answers[0])], [test.base.values, log_odds(answers[1])]))


def improve(finding: str, d, similar: dict, skill: str, judge, hermes, say, rounds: int = 3) -> dict:
    """d: this disease's rows with the column 'shown' (learn) or not (test). judge(requests) -> probabilities. hermes(message) -> text."""
    d = d.reset_index(drop=True); L, T = d[d.shown].reset_index(drop=True), d[~d.shown].reset_index(drop=True)
    text = {int(r.ecg_id): facts(r, finding, similar[int(r.ecg_id)]) for r in d.itertuples()}

    def apply(s, part, version, where):
        say(finding, "judging", version=version, where=where, n=len(part))
        p = np.asarray(judge([judge_request(s, text[int(i)], finding) for i in part.ecg_id], lambda n: say(finding, "progress", done=n, n=len(part))), float)
        say(finding, "judged", version=version, where=where, n=len(part), present=int(part.y.sum()), auroc=auc(part.y.values, p)); return p

    say(finding, "start", name=NAMES[finding], learn=len(L), learn_present=int(L.y.sum()), test=len(T), test_present=int(T.y.sum()), base=auc(T.y.values, T.base.values), rounds=rounds, skill=skill)
    pl, pt = apply(skill, L, 0, "learn"), apply(skill, T, 0, "test"); first, current, history, seen, note = skill, 0, [], set(), ""
    for k in range(1, rounds + 1):
        show = examples(L, pl, seen); wrong = sum(w == "WRONG" for _, w in show)
        cases = "\n\n".join(f"[{w}] reader said {100 * pl[j]:.0f}%, cardiologist: {'PRESENT' if L.y[j] else 'ABSENT'}\n{text[int(L.ecg_id[j])]}" for j, w in show)
        say(finding, "asking", round=k, wrong=wrong, right=len(show) - wrong, cases=[{"ecg_id": int(L.ecg_id[j]), "said": float(pl[j]), "present": bool(L.y[j]), "ok": w != "WRONG"} for j, w in show])
        msg = f"{note}Round {k} of {rounds}. Disease: {NAMES[finding]}.\n\nYour current skill:\n```markdown\n{skill.strip()}\n```\n\nPatients read with this skill:\n\n{cases}"
        try:
            for attempt in range(2):
                answer = hermes(msg)
                try:
                    idea, new = read_answer(answer, skill); break
                except ValueError as e:
                    if attempt:
                        raise
                    msg = f"I could not use that answer: {e}. Send it again in the required form."
        except ValueError as e:
            say(finding, "failed", round=k, why=str(e)); note = f"Round {k} gave no usable skill: {e}. "; history.append({"round": k, "kept": False, "failed": str(e)}); continue
        say(finding, "proposed", round=k, idea=idea, skill=new, old=skill)
        nl, nt = apply(new, L, k, "learn"), apply(new, T, k, "test"); r = compare(L, T, (pl, pt), (nl, nt)); kept = r["better_in"] >= KEEP_AT
        say(finding, "verdict", round=k, kept=kept, **r); history.append({"round": k, "idea": idea, "skill": new, "kept": kept, **r})
        note = (f"Result of round {k}: on patients you never saw, AUROC went from {r['auroc_old']:.3f} to {r['auroc_new']:.3f} and the error from {r['error_old']:.4f} to {r['error_new']:.4f}. "
                + ("KEPT: this is now the current skill.\n\n" if kept else "REJECTED: not clearly better, the previous skill is back.\n\n"))
        if kept:
            skill, pl, pt, current = new, nl, nt, k
    return {"finding": finding, "first": first, "final": skill, "version": current, "history": history}
