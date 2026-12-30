"""Skill loop with one goal: ECGFounder + XGBoost + Decision 2 together must predict better.

Differences from skill_loop.py: Decision 2 does not see the model scores (code adds them afterwards), Hermes writes several
versions per round, and a version is judged by what it adds to our probability.
  learn half of fold 8  Hermes sees these patients; the best version of a round is chosen here
  test half of fold 8   a version is KEPT only if it beats the best so far (at first: our probability alone)
  fold 9                one check at the end: no skill, starting skill, learned skill
"""
import re

import numpy as np
from sklearn.model_selection import GroupKFold

from .agent_findings import NAMES
from .combine import log_odds
from .rules import auc, nll
from .skill_loop import FACTS, KEEP_AT, Scale, body_of, facts, judge_request, paired, read_answer

NO_SKILL = "---\nname: none\n---\n\nJudge from the patient's values."

SYSTEM = """You are the ECG doctor who keeps one skill file per disease. A fast reader applies your skill to every patient whose ECG our models could not settle.
Our two trained models already give a probability. Code combines it with the reader's answer. The reader does NOT see the model probability.
Goal: the combination must predict better than our probability alone. So the reader must notice what our models miss; repeating the obvious signs adds nothing.

You see a summary of all learning patients, then single patients with the cardiologist's answer, our probability and the reader's answer.
Each round, write THREE different versions of the skill, each built on a different idea. At least one must be a bold change, such as a new structure, other evidence or graded scoring.

Rules:
- Look for patterns shared by several patients, above all among patients where our probability is wrong. Never write about a single patient.
- The skill may only use values the reader receives, under the same names. The reader cannot calculate; it can compare a value with a limit you give. Never mention the models or their probability in the skill.
- Say how strong each sign is, so that the reader's answers spread out instead of all being near 0% or 100%.
- Short and concrete, at most 300 words. Keep the header between the --- lines unchanged.
- You hear how every version did. Build on what helped and do not repeat what failed.

Answer in exactly this form, three times:
idea: <the pattern and what this version does, in one or two sentences>
```markdown
<the complete skill file>
```"""


def repair(d):
    """Heart axis, start of QRS in I and direction in V1 from the wave heights. The stored ones drift with the baseline."""
    i, f = d.R_I - d.S_I, d.R_aVF - d.S_aVF
    return d.assign(axis_deg=np.degrees(np.arctan2(f * 2 / 3 ** .5, i)).where(np.hypot(i, f) >= .1), i_initial=-d.Q_I, v1_net=(d.R_V1 - d.S_V1) / (d.R_V1 + d.S_V1 + 1e-9))


def summary(L, finding: str, similar: dict) -> str:
    """Typical values with and without the disease, separately where our probability is low and high."""
    x = L.assign(similar=[similar[int(i)] for i in L.ecg_id]); cut = x.prob.median(); out = []
    for name, part in (("low", x[x.prob <= cut]), ("high", x[x.prob > cut])):
        a, b = part[part.y == 1], part[part.y == 0]
        out.append(f"Our probability {name} ({'up to' if name == 'low' else 'above'} {100 * cut:.0f}%): {len(a)} with the disease, {len(b)} without. Median [middle half], with | without:")
        for k in [*FACTS[finding], "age", "similar"]:
            show = lambda v: "{:.3g} [{:.3g} to {:.3g}]".format(*np.nanpercentile(v.astype(float), [50, 25, 75])) if v.notna().any() else "none"
            out.append(f"  {k if k != 'similar' else 'similar past ECGs (of 50)'}: {show(a[k])} | {show(b[k])}")
    return "\n".join(out)


def read_versions(text: str, old: str) -> tuple[list[tuple[str, str]], list[str]]:
    """All usable (idea, skill) in the answer, and what was wrong with the others."""
    good, bad = [], []
    for part in re.findall(r"idea:.*?\n```(?:markdown|md)?\s*\n.*?\n```", text, re.S):
        try:
            idea, new = read_answer(part, old)
            if re.search(r"ecgfounder|xgboost|`probability`", body_of(new), re.I):
                raise ValueError("the skill mentions the models, which the reader does not see")
            good.append((idea, new))
        except ValueError as e:
            bad.append(str(e))
    return good[:3], bad or ([] if good else ["I found no idea with a ```markdown block"])


def cv_gain(d, p) -> tuple[float, float]:
    """(drop in error, AUROC) when the answers p join our probability; each patient is scored by weights learned on others."""
    y, z0, z1 = d.y.values, np.zeros(len(d)), np.zeros(len(d))
    for tr, te in GroupKFold(5).split(d, groups=d.patient):
        a, b = [d.base.values], [d.base.values, log_odds(p)]
        z0[te], z1[te] = (Scale([c[tr] for c in cols], y[tr])([c[te] for c in cols]) for cols in (a, b))
    return float((nll(y, z0) - nll(y, z1)).mean()), auc(y, z1)


def examples(d, p, seen: set, ours_wrong: int = 10, right: int = 4) -> list[int]:
    """Patients our probability gets most wrong, half with and half without the disease, plus typical correct ones."""
    y, miss, out = d.y.values, np.where(d.y == 1, 1 - d.prob, d.prob), []
    for v in (1, 0):
        k = [int(j) for j in np.argsort(-miss, kind="stable") if y[j] == v and int(d.ecg_id.iloc[j]) not in seen]
        out += k[:ours_wrong // 2]; rest = k[ours_wrong // 2:][::-1]; out += rest[:: max(len(rest) // (right // 2), 1)][:right // 2]
    seen |= {int(d.ecg_id.iloc[j]) for j in out}
    return out


def improve(finding: str, d, similar: dict, skill: str, judge, hermes, say, rounds: int, may_go=lambda: True) -> dict:
    """d: repaired fold 8 rows. judge(requests, tick) -> probabilities. hermes(round, message) -> text. may_go(): enough money for a round?"""
    d = d.reset_index(drop=True); L, T = d[d.shown].reset_index(drop=True), d[~d.shown].reset_index(drop=True)
    text = {int(r.ecg_id): facts(r, finding, similar[int(r.ecg_id)], scores=False) for r in d.itertuples()}

    def apply(s, part, label, where):
        say(finding, "judging", label=label, version=label, where=where, n=len(part))
        return np.asarray(judge([judge_request(s, text[int(i)], finding) for i in part.ecg_id], lambda n: say(finding, "progress", done=n, n=len(part))), float)

    ours = ([L.base.values], [T.base.values]); joined = lambda pl, pt: ([L.base.values, log_odds(pl)], [T.base.values, log_odds(pt)])
    say(finding, "start", goal="together", name=NAMES[finding], learn=len(L), learn_present=int(L.y.sum()), test=len(T), test_present=int(T.y.sum()), base=auc(T.y.values, T.base.values), rounds=rounds, skill=skill)
    pl, pt = apply(skill, L, "the starting skill", "learn"), apply(skill, T, "the starting skill", "test"); g, _ = cv_gain(L, pl); r = paired(L, T, ours, joined(pl, pt))
    say(finding, "point", version=0, auroc=r["auroc_new"]); first = {"skill": skill, "learn": pl, "test": pt}
    work, best, log, history, seen = {**first, "gain": g}, None, [f"starting skill: reader alone {auc(L.y.values, pl):.3f}, error of the combination {-1000 * g:+.1f}"], [], set()
    for k in range(1, rounds + 1):
        if not may_go():
            say(finding, "note", text="Stopping here to stay within the cost limit"); break
        show = examples(L, work["learn"], seen); q = work["learn"]
        cases = "\n\n".join(f"cardiologist: {'PRESENT' if L.y[j] else 'ABSENT'} | our probability {100 * L.prob[j]:.0f}% | reader {100 * q[j]:.0f}%\n{text[int(L.ecg_id[j])]}" for j in show)
        say(finding, "asking", round=k, cases=[{"ecg_id": int(L.ecg_id[j]), "said": float(q[j]), "ours": float(L.prob[j]), "present": bool(L.y[j]), "ok": bool((L.prob[j] >= .5) == (L.y[j] == 1))} for j in show])
        msg = (f"Round {k}. Disease: {NAMES[finding]}.\n\nResults so far (AUROC; change of the combination's error x1000, negative is better):\n" + "\n".join(log) +
               f"\n\nBest skill on the learning patients so far:\n```markdown\n{work['skill'].strip()}\n```\n\nSUMMARY OF ALL {len(L)} LEARNING PATIENTS\n{summary(L, finding, similar)}\n\nSINGLE PATIENTS\n\n{cases}")
        versions, bad = read_versions(hermes(k, msg), skill)
        if not versions:
            versions, bad = read_versions(hermes(k, f"I could not use that answer: {'; '.join(bad)}. Send all three versions again in the required form."), skill)
        if not versions:
            say(finding, "failed", round=k, why="; ".join(bad)); history.append({"round": k, "kept": False, "failed": bad}); continue
        tries = []
        for letter, (idea, new) in zip("ABC", versions):
            a = apply(new, L, f"version {k}{letter}", "learn"); g, _ = cv_gain(L, a); tries.append({"name": f"{k}{letter}", "idea": idea, "skill": new, "learn": a, "gain": g, "alone": auc(L.y.values, a)})
            log.append(f"{k}{letter}: reader alone {tries[-1]['alone']:.3f}, error of the combination {-1000 * g:+.1f}. Idea: {idea}")
        top = max(tries, key=lambda t: t["gain"]); say(finding, "tries", round=k, picked=top["name"], old=work["skill"], tries=[{x: t[x] for x in ("name", "idea", "skill", "gain", "alone")} for t in tries])
        top["test"] = apply(top["skill"], T, f"version {top['name']}", "test")
        r = paired(L, T, ours if best is None else joined(best["learn"], best["test"]), joined(top["learn"], top["test"])); kept = r["better_in"] >= KEEP_AT
        extra = {"alone_start": auc(T.y.values, pt), "alone_new": auc(T.y.values, top["test"])}
        say(finding, "verdict", round=k, version=top["name"], kept=kept, **r, **extra); history.append({"round": k, "kept": kept, "picked": top["name"], **r, **extra, "tries": [{x: t[x] for x in ("name", "idea", "skill", "gain", "alone")} for t in tries]})
        top["test_gain"] = paired(L, T, ours, joined(top["learn"], top["test"]))["gain"]; history[-1]["_top"] = top
        log.append(f"Round {k}: {top['name']} went to patients you never see: {'KEPT, clearly better' if kept else 'not clearly better than ' + ('our probability alone' if best is None else 'the kept version')}")
        if kept:
            best = top
        if top["gain"] > work["gain"]:
            work = top
    tops = [h.pop("_top") for h in history if "_top" in h]
    last = best or (max(tops, key=lambda t: t["test_gain"]) if tops else {**first, "name": "0"})        # fixed rule: kept, otherwise the best one on the test half
    return {"finding": finding, "kept": best is not None, "final_name": last["name"], "final": last["skill"], "first": skill, "history": history,
            "answers": {"first": np.r_[pl, pt], "final": np.r_[last["learn"], last["test"]]}, "order": np.r_[L.ecg_id, T.ecg_id]}


def final_check(finding, r, d8, d9, similar, judge, say) -> dict:
    """No skill, starting skill, learned skill on fold 9, alone and joined with our probability. Weights come from fold 8."""
    x8 = d8.set_index("ecg_id").loc[r["order"]].reset_index(); y = d9.y.values; say(finding, "final_start", version=r["final_name"], n=len(d9), present=int(y.sum()))
    text = [[facts(q, finding, similar[int(q.ecg_id)], scores=False) for q in d.itertuples()] for d in (x8, d9)]
    ask = lambda skill, t: np.asarray(judge([judge_request(skill, v, finding) for v in t], lambda n: say(finding, "progress", done=n, n=len(t))), float)
    answers = {"No skill": (ask(NO_SKILL, text[0]), ask(NO_SKILL, text[1])), "Starting skill": (r["answers"]["first"], ask(r["first"], text[1])), "Learned skill": (r["answers"]["final"], ask(r["final"], text[1]))}
    ours, join = ([x8.base.values], [d9.base.values]), lambda a: ([x8.base.values, log_odds(a[0])], [d9.base.values, log_odds(a[1])]); only = lambda a: ([log_odds(a[0])], [log_odds(a[1])])
    rows = {k: {"alone": auc(y, a[1]), "together": paired(x8, d9, ours, join(a))} for k, a in answers.items()}
    out = {"n": len(d9), "present": int(y.sum()), "ours": auc(y, d9.base.values), "rows": rows, "learned_vs_none": paired(x8, d9, only(answers["No skill"]), only(answers["Learned skill"])),
           "learned_vs_start": paired(x8, d9, only(answers["Starting skill"]), only(answers["Learned skill"]))}
    say(finding, "team_final", version=r["final_name"], kept=r["kept"], **out); return out
