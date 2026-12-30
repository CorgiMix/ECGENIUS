"""The Hermes runner and the 17 skills, tested with a pretend agent. No key, no network, no Hermes needed."""
import json
import re

import pytest

from ecg_guardian.agent_findings import FINDINGS, MEASUREMENTS
from test_agent_findings import ROOT, load

rh = load("scripts/run_hermes.py", "run_hermes")
GOOD = "PR is long.\nverdict: yes\nprobability: 0.9"


def entry(ecg_id=1, finding="avb1"):
    return {"ecg_id": ecg_id, "finding": finding, "ecgfounder_prob": 0.81, "ecgfounder_is_placeholder": False,
            "decide_prob": 0.77, "decision_model": "m", "pr_ms": 230, "qrs_ms": "not measurable"}


def pretend(*answers, tools=("ecgfounder", "decide"), tool_result="0.8", cost=0.01):
    """A factory for agents that call the given tools and then give the given answers, one per turn."""
    made = []

    class Agent:
        session_estimated_cost_usd = 0                     # what Hermes says for a model it has no price for
        session_output_tokens = round(cost / 7.50 * 1e6)

        def __init__(self, system_prompt):
            self.prompt, self.left = system_prompt, list(answers); made.append(self)

        def run_conversation(self, message, conversation_history=None, task_id=None):
            calls = [{"id": t, "function": {"name": t}} for t in tools]
            new = [{"role": "assistant", "content": "", "tool_calls": calls}]
            new += [{"role": "tool", "tool_call_id": t, "content": tool_result} for t in tools]
            return {"messages": (conversation_history or new) + [{"role": "assistant", "content": self.left.pop(0)}]}
    return Agent, made


@pytest.mark.parametrize("text, expected", [
    (GOOD, ("yes", 0.9)), ("**verdict:** not sure\n**probability:** 0.5", ("not_sure", 0.5)),
    ("verdict: no\nprobability: 1.7", ("no", None)), ("verdict: no\nprobability: 90", ("no", None)),
    ("I think yes", (None, None)), ("verdict: <yes|no|not_sure>\nprobability: 0.5", (None, 0.5))])
def test_reading_the_answer(text, expected):
    assert rh.parse_answer(text) == expected


def test_one_answer_has_every_field_and_no_label():
    agent, made = pretend(GOOD)
    r = rh.evaluate(entry(), "MY SKILL", agent, "gemini-helium")
    assert (r["verdict"], r["hermes_prob"], r["both_tools_called"]) == ("yes", 0.9, True)
    assert (r["ecgfounder_prob"], r["decide_prob"], r["model"]) == (0.81, 0.77, "gemini-helium")
    assert not {"label", "escalated_label", "scp_codes", "strat_fold"} & set(r)
    assert "MY SKILL" in made[0].prompt and "not measurable" in made[0].prompt
    assert "0.81" not in made[0].prompt and "0.77" not in made[0].prompt      # only the tools give these


def test_second_try_then_failed():
    agent, _ = pretend("hmm", GOOD)
    assert rh.evaluate(entry(), "s", agent, "gemini-helium")["verdict"] == "yes"
    agent, _ = pretend("hmm", "still hmm")
    r = rh.evaluate(entry(), "s", agent, "gemini-helium")
    assert r["verdict"] == "failed" and r["hermes_prob"] is None and "both_tools_called" in r


def test_a_missing_or_refused_tool_is_reported():
    agent, _ = pretend(GOOD, tools=("decide",))
    assert rh.evaluate(entry(), "s", agent, "gemini-helium")["both_tools_called"] is False
    agent, _ = pretend(GOOD, tool_result='{"error": "ECG 2 is not the active session ECG"}')
    assert rh.evaluate(entry(), "s", agent, "gemini-helium")["both_tools_called"] is False


def test_run_continues_where_it_stopped_and_respects_the_cost_limit(tmp_path):
    out, skills = tmp_path / "r.jsonl", {"avb1": "s"}
    entries = [entry(i) for i in range(1, 6)]
    agent, made = pretend(GOOD, cost=0.5)
    rh.run(entries, skills, out, agent, "gemini-helium", max_cost=1.0)
    assert len(made) == 2                                   # stopped at $1.00
    rh.run(entries, skills, out, agent, "gemini-helium", max_cost=10)
    assert [json.loads(x)["ecg_id"] for x in out.read_text().splitlines()] == [1, 2, 3, 4, 5]
    assert len(made) == 5                                   # nothing was asked twice


@pytest.mark.parametrize("finding", FINDINGS)
def test_every_skill_is_complete_and_uses_real_measurement_names(finding):
    text = (ROOT / "skills" / finding / "SKILL.md").read_text(encoding="utf-8")
    for section in ("## Definition", "## Evidence for", "## Evidence against", "## Decision rule"):
        assert section in text
    names = set(re.findall(r"`([a-z0-9_]+)`", text))
    assert names and names <= set(MEASUREMENTS), names - set(MEASUREMENTS)
    assert not re.search(r"\bfold|patient_id|PTB", text, re.I)


def test_cost_is_counted_from_tokens():
    class Agent:
        session_input_tokens, session_cache_read_tokens, session_output_tokens = 1_000_000, 1_000_000, 1_000_000
    assert rh.usage(Agent, "gemini-helium")["cost_usd"] == pytest.approx(1.50 + 0.075 + 7.50)
