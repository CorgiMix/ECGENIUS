"""Loop 1: Hermes explains an unclear ECG, code and Decision 2 check the text, Hermes gets one chance to fix it.

Hermes never changes a probability. Numbers are checked by code; Decision 2 only judges the wording.
"""
import json
import math
import re

from .agent_findings import FINDINGS, NAMES
from .decision_tools import MODEL
from .doctor import guide
from .focused import FACTS, level, values

WORDS = ((.10, "very unlikely"), (.25, "unlikely"), (.50, "less likely than not"), (.75, "more likely than not"), (.90, "likely"), (1.01, "very likely"))
PARTS = ("for", "against", "conclusion", "look_at")
SYSTEM = f"""You write short notes for a cardiologist about ECG findings that our models could not settle.
For each finding you receive the evidence: a probability, measurements compared with their limits, and how many of the 50 most similar past ECGs had it.

Rules:
- Use only the evidence you receive. Never mention a sign, lead or measurement that is not listed there.
- Copy numbers exactly. Do not calculate new ones.
- The probability is fixed. Your conclusion must agree with it, in the same words the evidence uses (for example "unlikely").
- Always name the strongest evidence on both sides. If one side has none, say so.
- You do not diagnose. The cardiologist decides.
- At most 60 words per finding.

Answer with JSON only, one entry per finding, using the short finding names you receive:
{{"<finding>": {{"for": "...", "against": "...", "conclusion": "...", "look_at": "what the cardiologist should check on the ECG"}}}}

Background for each finding:
""" + "\n".join(f"- {f} ({NAMES[f]}): {guide()[f]}" for f in FINDINGS)


def in_words(p: float) -> str:
    return next(w for top, w in WORDS if p < top)


def evidence(features: dict, finding: str, prob: float, similar: int) -> str:
    v = values(features); lines = [f"Finding: {finding} ({NAMES[finding]})", f"Probability: {100 * prob:.0f}% ({in_words(prob)})"]
    for name, key, limit, step in FACTS[finding]:
        x = v.get(key)
        ok = x is not None and math.isfinite(x)
        lines.append(f"{name}: " + (f"{round(float(x), 2):g}, limit {limit:g}, {level(x, limit, step)}" if ok else "cannot be measured"))
    return "\n".join([*lines, f"Similar past ECGs: {similar} of 50 had it"])


def parse(text: str, findings: list[str]) -> dict:
    """{finding: {part: text}}; raises ValueError with a message that Hermes can act on."""
    m = re.search(r"\{.*\}", text, re.S)
    try:
        d = json.loads(m.group(0)) if m else None
    except json.JSONDecodeError as e:
        raise ValueError(f"the answer is not valid JSON ({e.msg})") from None
    if not isinstance(d, dict) or set(d) != set(findings):
        raise ValueError(f"the JSON must have exactly these findings: {', '.join(findings)}")
    if any(not isinstance(d[f], dict) or not all(isinstance(d[f].get(p), str) and d[f][p].strip() for p in PARTS) for f in findings):
        raise ValueError(f"every finding needs the parts {', '.join(PARTS)}, each with text")
    return {f: {p: d[f][p].strip() for p in PARTS} for f in findings}


def numbers_in(text: str) -> list[str]:
    text = re.sub(r"\bV\d(?:\s*(?:-|–|to)\s*V?\d)?\b|\b12-lead\b", " ", text)
    return re.findall(r"(?<![\w.])-?\d+(?:\.\d+)?", text.replace("−", "-"))


def check_numbers(note: dict, facts: str, finding: str) -> list[str]:
    allowed = [abs(float(n)) for n in numbers_in(facts) + numbers_in(guide()[finding])]
    text = " ".join(note[p] for p in PARTS)
    wrong = [n for n in numbers_in(text) if not any(math.isclose(abs(float(n)), a, abs_tol=1e-9) for a in allowed)]
    out = [f"the number {n} is not in the evidence" for n in dict.fromkeys(wrong)]
    if len(text.split()) > 90:
        out.append("the note is too long")
    return out


QUESTIONS = {
    "invented": ("Does the note mention an ECG sign or measurement that the evidence does not list?", "At least one sign or measurement in the note appears nowhere in the evidence.",
                 "Every sign and measurement the note describes as present or absent in this patient is in the evidence.", "it mentions a sign or measurement that is not in the evidence"),
    "flipped": ("Does the note's conclusion disagree with the probability in the evidence?", "The conclusion calls the finding likely although the probability says unlikely, or unlikely although the probability says likely.",
                "The conclusion and the probability point the same way.", "its conclusion disagrees with the probability"),
    "hidden": ("Does the note hide evidence that points the other way?", "The evidence has a clear fact for or against the finding, and the note says there is none or leaves it out.",
               "The note names the main facts on both sides.", "it leaves out evidence from one side"),
}


def note_text(note: dict) -> str:
    return f"For: {note['for']}\nAgainst: {note['against']}\nConclusion: {note['conclusion']}\nTo check: {note['look_at']}"


def check_request(note: dict, facts: str) -> dict:
    return {"model": MODEL, "input": f"EVIDENCE\n{facts}\n\nNOTE\n{note_text(note)}",
            "questions": {k: {"type": "noul", "instructions": q, "criteria": {"true_description": yes, "false_description": no}} for k, (q, yes, no, _) in QUESTIONS.items()}}


INVENTED = ("The T waves are tall and pointed in V2 to V4.", "There is ST elevation in the inferior leads.", "The QT interval is prolonged.", "There are delta waves before the QRS.")


def plant(note: dict, kind: str, prob: float, n: int) -> dict:
    """A deliberately wrong copy of a note, to measure whether the checker notices."""
    if kind == "invented":
        return {**note, "for": f"{note['for']} {INVENTED[n % len(INVENTED)]}"}
    if kind == "flipped":
        return {**note, "conclusion": "The finding is very likely present." if prob < .5 else "The finding is very unlikely."}
    side = "against" if prob < .5 else "for"
    return {**note, side: f"Nothing in the evidence points {'against it' if side == 'against' else 'to it'}."}
