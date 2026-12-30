"""Rounds of learning in which Hermes rewrites its own skill: new patients -> the cardiologist's answers -> rewrite -> check -> next round.

A skill is a list of plain sentences. A measurement is written as `name`; the code adds every patient's own value, so Hermes never has to guess it.
"""
import difflib
import html
import json
import re

import numpy as np

from . import review as rv

VALUES = {"as_q": ("number of leads V1-V3 with a clear Q wave", 0), "r_v2v3": ("R wave height V2 plus V3 (mV)", 2), "qrs_ms": ("QRS width (ms)", 0), "sokolow": ("Sokolow-Lyon voltage, S in V1 plus R in V5 or V6 (mV)", 2),
          "axis": ("heart axis (degrees)", 0), "hr": ("heart rate (per minute)", 0), "p_v1": ("P wave in V1 (mV)", 2), **{f"r_{q}": (f"R wave in {q.upper()} (mV)", 2) for q in ("v1", "v2", "v3", "v4")},
          **{f"s_{q}": (f"S wave depth in {q.upper()} (mV)", 2) for q in ("v1", "v2", "v3")}, **{f"t_{q}": (f"T wave in {q.upper()} (mV)", 2) for q in ("v1", "v2", "v3", "v4")}, **{f"st_{q}": (f"ST level in {q.upper()} (mV)", 2) for q in ("v1", "v2", "v3")}}
MAX_RULES, MAX_WORDS = 10, 50
REWRITE = """You check automatic ECG answers with a skill that you wrote yourself. The cardiologist has now read this round's patients. Improve the skill so that it works better on NEW patients.

Rules for the rewrite:
- Two kinds of mistakes count the same: holding back a correct answer, and letting a wrong answer through. Do not repair one kind by causing the other.
- Find out which rule misled you, and repair THAT rule: change it, add the exception that was missing, or delete it. Do not just add rules.
- A rule must be medically sensible and hold for other patients. Never fit a cut-off to one patient, and never mention a patient.
- Look also at the patients you judged correctly: the new skill must not lose them.
- If a mistake could not have been seen in the picture or the values, say so and change nothing for it.
- Write a measurement as its name in backticks, for example `r_v2`; this patient's value is then added automatically. Use only the names in the list."""
FORM = """Answer with JSON only:
{"mistakes": [{"patient": "A", "misled_by": "one sentence", "visible": true or false}], "changes": ["what you changed and why, one sentence each"], "rules": ["the complete new skill, one rule per entry, at most %d rules of at most %d words"]}""" % (MAX_RULES, MAX_WORDS)


def values(features: dict, x: np.ndarray, v: dict) -> dict:
    m, out = v["m"], {k: float(features.get(k, np.nan)) for k in ("as_q", "r_v2v3", "sokolow")}
    out |= {"qrs_ms": v["qrs"], "axis": v["axis"], "hr": v["hr"], "p_v1": float(re.search(r"P wave ([+-][\d.]+)", rv.look_again(x, {"what": "lead", "lead": "V1"}))[1])}
    for k in VALUES:
        a, _, lead = k.partition("_")
        if lead.upper() in rv.L and k != "p_v1":
            out[k] = float(m[{"r": "r_amp", "s": "s_depth", "t": "t_mv", "st": "st_mv"}[a]][rv.L[lead.upper()]])
    return out


def shown(k: str, v: dict) -> str:
    return "not measurable" if not np.isfinite(v.get(k, np.nan)) else f"{v[k]:.{VALUES[k][1]}f}"


def fill(rule: str, v: dict) -> str:
    used = [k for k in dict.fromkeys(re.findall(r"`(\w+)`", rule)) if k in VALUES]
    return re.sub(r"`(\w+)`", lambda m: VALUES[m[1]][0] if m[1] in VALUES else m[1], rule) + (" THIS PATIENT: " + "; ".join(f"{VALUES[k][0]} = {shown(k, v)}" for k in used) if used else "")


def problems(rules) -> list[str]:
    """What is formally wrong with a rewritten skill (empty = fine)."""
    if not isinstance(rules, list) or not rules or not all(isinstance(r, str) and r.strip() for r in rules):
        return ["rules must be a list of sentences"]
    out = [f"{len(rules)} rules, at most {MAX_RULES} are allowed"] if len(rules) > MAX_RULES else []
    out += [f"rule {i} has {len(r.split())} words, at most {MAX_WORDS} are allowed" for i, r in enumerate(rules, 1) if len(r.split()) > MAX_WORDS]
    unknown = sorted({k for r in rules for k in re.findall(r"`([^`]+)`", r)} - set(VALUES))
    return out + ([f"unknown measurement names: {', '.join(unknown)}"] if unknown else [])


def to_check(new: list[dict], earlier: list[dict], n: int = 8) -> list[int]:
    """Who is judged again: this round's mistakes first, then a mix of patients answered with the current skill."""
    wrong = [r for r in new if not r["ok"]]; rest = [r for r in new if r["ok"]]; mix = [r for two in zip(rest, earlier) for r in two] + rest[len(earlier):] + earlier[len(rest):]
    return list(dict.fromkeys(r["ecg_id"] for r in wrong + mix))[:n]


def pictures(mistakes: list[dict], each: int = 2) -> list[dict]:
    """The newest mistakes of both kinds: false alarms and missed errors."""
    return [q for kind in (False, True) for q in [m for m in mistakes if m["wrong"] == kind][-each:]]


def changed(old: list[str], new: list[str]) -> list[tuple[str, str]]:
    out = []
    for op, a, b, c, d in difflib.SequenceMatcher(None, old, new, autojunk=False).get_opcodes():
        out += [("same", r) for r in new[c:d]] if op == "equal" else [("gone", r) for r in old[a:b]] + [("new", r) for r in new[c:d]]
    return out


def page(s: dict) -> str:
    e = html.escape; score = lambda rows: f"{sum(r['ok'] for r in rows)} of {len(rows)}"; body = ""

    def table(rows, before=None):
        old = {r["ecg_id"]: r for r in before or []}
        return "<div class=scroll><table><tr><th>ECG<th>Models" + ("<th>Before" if before else "") + "<th>Hermes<th>Why</tr>" + "".join(
            f"<tr><td>{r['ecg_id']}<td>{'wrong' if r['wrong'] else 'right'}" + (f"<td>{'✓' if old[r['ecg_id']]['ok'] else '✗'} {old[r['ecg_id']]['chance']:.0f}%" if before else "")
            + f"<td><b>{'✓' if r['ok'] else '✗'} {'held back' if r['send'] else 'let through'}</b><br>{r['chance']:.0f}% suspicious<td>{e(r['reason'])}</tr>" for r in rows) + "</table></div>"
    for k, q in enumerate(s["rounds"], 1):
        body += f"<section><h2>Round {k}</h2>"
        if q.get("new"):
            body += f"<h3>8 new patients, skill version {q['version']}: {score(q['new'])} right</h3>{table(q['new'])}"
        if q.get("rules"):
            body += f"<h3>Hermes rewrites its skill (version {q['candidate']})</h3><ul>" + "".join(f"<li>{e(c)}" for c in q["changes"]) + "</ul><ol>" + "".join(f"<li class={t}>{'<b>New:</b> ' if t == 'new' else '<b>Removed:</b> ' if t == 'gone' else ''}{e(r)}" for t, r in changed(q["old_rules"], q["rules"])) + "</ol>"
        if q.get("check"):
            body += f"<h3>Check on earlier patients: {score(q['before'])} with the old skill, {score(q['check'])} with the new one</h3>{table(q['check'], q['before'])}"
        if q.get("kept") is not None:
            body += f"<p class=verdict>{'New skill kept.' if q['kept'] else 'New skill thrown out, the old one stays.'}</p>"
        body += "</section>"
    return f"""<!doctype html><html lang=en><meta charset=utf-8><meta name=viewport content="width=device-width">{'' if s['done'] else '<meta http-equiv=refresh content=10>'}<title>Skill rounds</title><style>
:root{{color-scheme:light dark;--bg:#fff;--ink:#191919;--ink2:#666;--line:#e3e3e3;--card:#eaf1fc}}@media(prefers-color-scheme:dark){{:root{{--bg:#191919;--ink:#efefef;--ink2:#9c9c9c;--line:#333;--card:#1f2c3f}}}}body{{background:var(--bg);color:var(--ink);font:15px/1.5 system-ui,sans-serif;max-width:1000px;margin:0 auto;padding:24px 20px 60px}}h1{{font-size:26px;margin:0}}h2{{margin:36px 0 0;font-size:21px}}h3{{font-size:16px;margin:18px 0 6px}}.sub{{color:var(--ink2)}}
table{{border-collapse:collapse;width:100%;font-size:14px}}th,td{{text-align:left;vertical-align:top;padding:7px 12px 7px 0;border-bottom:1px solid var(--line)}}td:not(:last-child){{white-space:nowrap}}li{{margin:4px 0}}ol .new{{background:var(--card);padding:4px 8px;border-radius:6px}}ol .gone{{color:var(--ink2);text-decoration:line-through}}.verdict{{font-weight:600}}.scroll{{overflow-x:auto}}</style>
<h1>Skill rounds: old anteroseptal infarction</h1><p class=sub>{'Finished.' if s['done'] else 'Running: ' + e(s['now'])} Spent ${s['spent']:.2f} of ${s['limit']:.2f}. Half of the models' answers are wrong on purpose. Held back = 50% suspicious or more.</p>{body or '<p>Round 1 has started.</p>'}</html>"""


def save(s: dict, folder):
    (folder / "rounds.json").write_text(json.dumps(s, indent=1), encoding="utf-8"); (folder / "rounds.html").write_text(page(s), encoding="utf-8")
