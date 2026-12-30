"""Who decides the next tool. Same tools and same safety rules for all.

RulePolicy    fixed: student, check by ECGFounder, then ask about every doubtful finding.
AgreePolicy   fixed: same, but a doubt is settled when ECGFounder and XGBoost give the same answer.
GeminiPolicy  the autonomous agent: a language model picks each step from what it has seen so far.
HeliumPolicy  same loop, with Gemini Helium as the mind and three readers: ECGFounder, Gemini Decision 2 on the
              measurements in words, Gemini Decision 2 on the picture.
"""

import json
import os
import time

from .findings import KEYS, NAMES
from .harness import MAX_QUESTIONS, READERS, TOOLS

# Fewest mistakes of the 3 models compared on 120 fold-9 ECGs (12%; 3.5-flash-lite 22%, 3.1-flash-lite 26%).
AGENT_MODEL = os.environ.get("AGENT_MODEL", "gemini-3.8-flash")

SYSTEM = f"""You are ECG Guardian, an agent that reads one 12-lead ECG with tools and supports a cardiologist.
You decide which tool to use next. Goal: a correct report on 17 findings with as few questions as possible.

How to work:
- Start with run_student (our CNN answers first), then run_ecgfounder (it checks the student). A finding that is not in "doubtful" is reliable: keep ECGFounder's answer (present when above 0.5).
- For each doubtful finding, gather evidence: second_opinion, the relevant measurements, recall_memory.
- When the evidence clearly points one way, settle it yourself. When it conflicts or is weak, ask_cardiologist.
  A missed disease is worse than one more question.
- More than {MAX_QUESTIONS} findings you cannot settle: submit with refer=true.
- The cardiologist's answers are final.
- End with submit_report. The explanation is 1 to 3 short sentences for the cardiologist, using only facts the tools gave you.

Findings: {json.dumps(NAMES)}"""


class RulePolicy:
    name = "rule"

    def start(self, case):
        self.stage = 0

    def settled(self, case, k):
        return False

    def next(self, case, last):
        if case.student and case.first_answer is None:
            return "run_student", {}
        if case.p is None:
            return "run_ecgfounder", {}
        todo = [k for k in case.open_doubts() if not self.settled(case, k)]
        if todo and len(case.answers) < MAX_QUESTIONS:
            return "ask_cardiologist", {"finding": todo[0], "reason": f"ECGFounder gives {case.p[todo[0]]:.0%}"}
        return "submit_report", {"present": [k for k in KEYS if case.p[k] > 0.5], "refer": bool(todo),
                                 "explanation": "Fixed rule: ECGFounder's answers plus the cardiologist's."}


class AgreePolicy(RulePolicy):
    name = "agree"

    def settled(self, case, k):
        return (case.opinion([k])[k] > 0.5) == (case.p[k] > 0.5)


class GeminiPolicy:
    name, system, tools = "gemini", SYSTEM, TOOLS

    def __init__(self, client=None, model=AGENT_MODEL):
        from google import genai
        self.client, self.model = client or genai.Client(api_key=os.environ["GEMINI_API_KEY"]), model
        self.tokens = [0, 0]

    def start(self, case):
        from google.genai import types
        self.t = types
        self.config = types.GenerateContentConfig(
            system_instruction=self.system, temperature=0.0,
            tools=[types.Tool(function_declarations=[types.FunctionDeclaration(
                name=t["name"], description=t["description"], parameters_json_schema=t["parameters"]) for t in self.tools])],
            tool_config=types.ToolConfig(function_calling_config=types.FunctionCallingConfig(mode="ANY")),
            automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True))
        self.chat = [types.Content(role="user", parts=[types.Part(text="A new ECG has arrived. Read it.")])]
        self.queue, self.results, self.call = [], [], None

    def next(self, case, last):
        # The model may ask for several tools at once: they run one by one, then all results go back together.
        if self.call is not None:
            self.results.append(self.t.Part(function_response=self.t.FunctionResponse(
                id=self.call.id, name=self.call.name, response={"result": last})))
        if not self.queue:
            if self.results:
                self.chat.append(self.t.Content(role="user", parts=self.results)); self.results = []
            self.queue = self._ask()
        self.call = self.queue.pop(0)
        return self.call.name, dict(self.call.args or {})

    def _ask(self):
        for attempt in range(5):
            try:
                r = self.client.models.generate_content(model=self.model, contents=self.chat, config=self.config)
                if r.function_calls:
                    u = r.usage_metadata
                    self.tokens[0] += u.prompt_token_count or 0; self.tokens[1] += (u.candidates_token_count or 0) + (u.thoughts_token_count or 0)
                    self.chat.append(r.candidates[0].content)
                    return list(r.function_calls)
                error = RuntimeError("the model did not call a tool")
            except Exception as e:                               # rate limit or network problem: wait and retry
                error = e
            if attempt < 4:
                time.sleep(2 ** attempt)
        raise error


HELIUM_SYSTEM = f"""You are ECG Guardian, an agent that reads one 12-lead ECG with tools and supports a cardiologist.
You decide which tool to use next. Goal: a correct report on 17 findings with as few questions as possible.

How to work:
- Start with run_ecgfounder, the most reliable reader. A finding that is not in "doubtful" is reliable: keep its answer (present when above 0.5).
- No doubtful finding: submit the report.
- Otherwise call read_text, then read_photo. Both are weaker than ECGFounder and their scores are not calibrated: use them only for the doubtful findings.
- When ECGFounder, the text and the picture clearly point the same way, settle the finding yourself. When they conflict or are weak, ask_cardiologist.
  A missed disease is worse than one more question.
- More than {MAX_QUESTIONS} findings you cannot settle: submit with refer=true.
- The cardiologist's answers are final.
- End with submit_report. The explanation is 1 to 3 short sentences for the cardiologist, using only facts the tools gave you.

Findings: {json.dumps(NAMES)}"""


class HeliumPolicy(GeminiPolicy):
    name, system = "helium", HELIUM_SYSTEM
    tools = [t for t in TOOLS if t["name"] == "run_ecgfounder"] + READERS + \
            [t for t in TOOLS if t["name"] in ("ask_cardiologist", "submit_report")]

    def __init__(self, client=None, model="gemini-helium"):
        super().__init__(client, model)
