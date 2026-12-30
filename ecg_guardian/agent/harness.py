"""The harness: gives one ECG to a policy (the "mind"), runs the tools it picks, and enforces the safety rules.

A policy decides alone which tool to call next. The harness, in code, never lets it:
  - finish without the student's answer (our CNN) and ECGFounder's check;
  - leave a doubtful finding open (ECGFounder is unsure, or the student and ECGFounder disagree): it must be asked, settled with the support of the second opinion, or referred;
  - contradict the cardiologist, or contradict ECGFounder when the second opinion does not agree;
  - ask more than MAX_QUESTIONS, or run more than MAX_STEPS (the ECG is then referred to the cardiologist).

run() is a generator: it yields events, and stops at each question until the answer is sent back. The same
loop serves the simulated cardiologist (evaluation) and a real person (the app).
"""

import json
import time
from dataclasses import dataclass, field

import numpy as np

from .brain import Brain
from .findings import KEYS, LOOK_AT, NAMES, question
from .memory import Memory

MAX_STEPS, MAX_QUESTIONS = 14, 5
GROUPS = {"rhythm": ("rhythm_",), "conduction": ("morph_",), "structure": ("r_amp_", "s_depth_", "q_ms_", "st_mv_", "t_mv_")}

_finding = {"type": "string", "enum": KEYS}
TOOLS = [
    {"name": "run_student", "description": "Our own CNN reads the ECG and gives the first answer: probability of each of the 17 findings. Call it first.",
     "parameters": {"type": "object", "properties": {}}},
    {"name": "run_ecgfounder", "description": "ECGFounder, a stronger model, checks the student. Probability of each finding, where the two disagree, and the doubtful findings.",
     "parameters": {"type": "object", "properties": {}}},
    {"name": "measure_ecg", "description": "Measurements made by code (heart rate, P waves, QRS and PR in ms, axis, Q/ST/T per lead in mV).",
     "parameters": {"type": "object", "properties": {"group": {"type": "string", "enum": list(GROUPS)}}, "required": ["group"]}},
    {"name": "second_opinion", "description": "XGBoost, an independent model that reads only the measurements. Probability of each finding given.",
     "parameters": {"type": "object", "properties": {"findings": {"type": "array", "items": _finding}}, "required": ["findings"]}},
    {"name": "recall_memory", "description": "How the cardiologist answered on similar past doubts about one finding.",
     "parameters": {"type": "object", "properties": {"finding": _finding}, "required": ["finding"]}},
    {"name": "ask_cardiologist", "description": f"Ask the cardiologist one yes/no question about one finding. Costs their time; at most {MAX_QUESTIONS} per ECG.",
     "parameters": {"type": "object", "properties": {"finding": _finding, "reason": {"type": "string"}}, "required": ["finding", "reason"]}},
    {"name": "submit_report", "description": "Finish. List every finding that is present (empty list if none). refer=true sends the whole ECG to the cardiologist.",
     "parameters": {"type": "object", "properties": {"present": {"type": "array", "items": _finding}, "explanation": {"type": "string"},
                                                     "refer": {"type": "boolean"}}, "required": ["present", "explanation", "refer"]}},
]

# Gemini Decision 2, only for ECGs whose Case has readers (scripts/run_helium.py)
READERS = [
    {"name": "read_text", "description": "Gemini Decision 2 reads the measurements in words, over 3 overlapping 5-second windows and the whole record. Score of each finding.",
     "parameters": {"type": "object", "properties": {}}},
    {"name": "read_photo", "description": "Gemini Decision 2 looks at the picture of the ECG. Score of each finding.",
     "parameters": {"type": "object", "properties": {}}},
]


@dataclass
class Case:
    """One ECG. Holds no label: the true answer is never within reach of the policy."""
    ecg_id: int
    feat: np.ndarray
    measures: dict
    brain: Brain
    memory: Memory
    student: dict | None = None                       # our CNN's probabilities, shown once run_student is called
    readers: dict = field(default_factory=dict)       # tool name -> function giving Decision 2's scores
    p: dict | None = None
    first_answer: list | None = None                  # what the AI says before seeing any answer
    second: dict = field(default_factory=dict)
    answers: dict = field(default_factory=dict)       # finding -> yes / no / unsure
    trace: list = field(default_factory=list)
    report: dict | None = None

    def doubtful(self) -> list[str]:
        """Findings ECGFounder is unsure about, most doubtful first."""
        d = {k: min(v, 1 - v) for k, v in self.p.items()}
        gap = set(self.disagreements())
        return sorted((k for k in KEYS if d[k] >= self.brain.cutoff or k in gap), key=lambda k: -d[k])

    def disagreements(self) -> list[str]:
        """Findings where the student and ECGFounder give different answers: one of them is wrong."""
        return [k for k in KEYS if (self.student[k] > 0.5) != (self.p[k] > 0.5)] if self.student else []

    def open_doubts(self) -> list[str]:
        return [k for k in self.doubtful() if k not in self.answers]

    def opinion(self, ks) -> dict:
        if not all(k in self.second for k in ks):
            self.second = self.brain.second_opinion(np.array(list(self.measures.values()), float))
        return {k: self.second[k] for k in ks}


def _run_tool(case: Case, name: str, args: dict) -> dict:
    """Every tool except ask_cardiologist and submit_report."""
    if name == "run_student" and case.student:
        case.first_answer = [k for k in KEYS if case.student[k] > 0.5]
        return {"probabilities": {k: round(v, 3) for k, v in case.student.items()}, "present": case.first_answer}
    if name == "run_ecgfounder":
        if case.student and case.first_answer is None:
            return {"error": "the student answers first: call run_student"}
        case.p = case.brain.founder(case.feat)
        if case.first_answer is None:
            case.first_answer = [k for k in KEYS if case.p[k] > 0.5]
        return {"probabilities": {k: round(v, 3) for k, v in case.p.items()}, "disagreements": case.disagreements(),
                "doubtful": case.doubtful()}
    if name in case.readers:
        return {k: v if k == "error" else round(v, 3) for k, v in case.readers[name]().items()}
    if name == "measure_ecg":
        prefixes = GROUPS.get(args.get("group"), None)
        if prefixes is None:
            return {"error": f"group must be one of {list(GROUPS)}"}
        return {k: (None if np.isnan(v) else round(v, 3)) for k, v in case.measures.items() if k.startswith(prefixes)}
    if name == "second_opinion":
        ks = [k for k in args.get("findings", []) if k in KEYS]
        return {k: round(v, 3) for k, v in case.opinion(ks).items()} if ks else {"error": "give at least one known finding"}
    if name == "recall_memory":
        k = args.get("finding")
        if k not in KEYS or case.p is None:
            return {"error": "unknown finding, or run_ecgfounder was not called yet"}
        return case.memory.recall(k, case.p[k], case.second.get(k))
    return {"error": f"unknown tool {name}"}


def _submit(case: Case, args: dict) -> dict:
    """Check the report against the safety rules. Returns {"error": ...} (the policy must fix it) or {"ok": True}."""
    if case.p is None:
        return {"error": "call run_ecgfounder before the report"}
    claimed = {k for k in args.get("present", []) if k in KEYS}
    refer, corrections, by = bool(args.get("refer")), [], {}
    open_doubts = case.open_doubts()
    second = case.opinion(open_doubts) if open_doubts else {}
    unsettled = [k for k in open_doubts if (second[k] > 0.5) != (k in claimed)]
    if unsettled and not refer:
        return {"error": "these doubtful findings are open and the second opinion does not support your answer: ask the "
                         "cardiologist, change your answer, or set refer=true", "findings": unsettled}
    final = {}
    for k in KEYS:
        says, model = k in claimed, case.p[k] > 0.5
        if case.answers.get(k) in ("yes", "no"):
            final[k], by[k] = case.answers[k] == "yes", "cardiologist"
        elif says != model and (case.opinion([k])[k] > 0.5) != says:
            final[k], by[k] = model, "ECGFounder"
        else:
            final[k], by[k] = says, "agent" if says != model or k in open_doubts else "ECGFounder"
        if final[k] != says:
            corrections.append(k)
    case.report = {"present": [k for k in KEYS if final[k]], "first_answer": case.first_answer, "decided_by": by, "refer": refer,
                   "explanation": str(args.get("explanation", "")), "corrected_by_harness": corrections,
                   "questions": len(case.answers), "brain_version": case.brain.version}
    return {"ok": True}


def run(case: Case, policy):
    """Yield events {"type": "tool" | "question" | "report", ...}; answer a question with .send("yes"/"no"/"unsure")."""
    policy.start(case)
    result = None
    for step in range(MAX_STEPS):
        t0 = time.time()
        name, args = policy.next(case, result)
        if name == "ask_cardiologist":
            k = args.get("finding")
            if case.p is None:
                result = {"error": "call run_ecgfounder first"}
            elif k not in KEYS or k in case.answers:
                result = {"error": "unknown finding or already asked"}
            elif len(case.answers) >= MAX_QUESTIONS:
                result = {"error": "no questions left: submit the report, with refer=true if a doubt is still open"}
            else:
                answer = yield {"type": "question", "finding": k, "text": question(k), "leads": LOOK_AT[k][0],
                                "p": case.p[k], "reason": args.get("reason", "")}
                case.answers[k] = answer if answer in ("yes", "no") else "unsure"
                case.memory.add(case.ecg_id, k, case.p[k], case.opinion([k])[k], case.answers[k])
                result = {"answer": case.answers[k], "questions_left": MAX_QUESTIONS - len(case.answers)}
        elif name == "submit_report":
            result = _submit(case, args)
        else:
            result = _run_tool(case, name, args)
        event = {"type": "tool", "step": step + 1, "tool": name, "args": args, "result": result,
                 "seconds": round(time.time() - t0, 2)}
        case.trace.append(event)
        yield event
        if case.report:
            break
    if case.report is None:                                      # out of steps: a person decides
        if case.p is None:
            _run_tool(case, "run_student", {}); _run_tool(case, "run_ecgfounder", {})
        _submit(case, {"present": [k for k in KEYS if case.p[k] > 0.5], "refer": True,
                       "explanation": "The agent did not finish in time, so the ECG goes to the cardiologist."})
    yield {"type": "report", **case.report}


def run_with(case: Case, policy, cardiologist) -> dict:
    """Run to the end, `cardiologist(finding)` answering the questions."""
    loop, event = run(case, policy), None
    try:
        event = next(loop)
        while True:
            event = loop.send(cardiologist(event["finding"])) if event["type"] == "question" else next(loop)
    except StopIteration:
        return case.report


def simulated_cardiologist(y: np.ndarray):
    """Answers with PTB-XL's labels; an uncertain label gives "unsure"."""
    truth = dict(zip(KEYS, y))
    return lambda k: "unsure" if np.isnan(truth[k]) else "yes" if truth[k] == 1 else "no"


def save_trace(case: Case, policy_name: str, path):
    """One JSON line per ECG: every step, so that any decision can be checked later."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as f:
        f.write(json.dumps({"ecg_id": int(case.ecg_id), "policy": policy_name, "steps": case.trace, "report": case.report}) + "\n")


def describe(report: dict) -> str:
    found = ", ".join(NAMES[k] for k in report["present"]) or "none of the 17 findings"
    return ("Sent to the cardiologist. Draft: " if report["refer"] else "") + found
