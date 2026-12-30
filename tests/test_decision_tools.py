import json

import numpy as np
import pytest

from ecg_guardian import decision_tools as dt
from ecg_guardian.agent_findings import FINDINGS


def test_every_finding_has_both_kinds_of_question():
    assert set(dt.CRITERIA) == set(dt.LOOK_FOR) == set(FINDINGS)
    body = dt.picture_request(b"png")
    assert set(body["questions"]) == set(FINDINGS) and body["input"][1]["type"] == "image"


def test_no_lead_is_cut_off_or_overlaps():
    rng = np.random.default_rng(0)
    x = rng.normal(0, .1, (5000, 12)); x[::500, 10] = 4.0; x[5::500, 7] = -3.0          # very tall beats
    y = dt.row_offsets(x)
    lows, highs = y + x.min(0), y + x.max(0)
    assert (lows[:-1] > highs[1:]).all()
    assert dt.draw_ecg(x)[:8] == b"\x89PNG\r\n\x1a\n"


def test_answers_are_saved_and_the_cost_limit_stops(tmp_path, monkeypatch):
    sent = []
    def fake(self, body):
        sent.append(body)
        return {"answers": {k: {"noul": .3} for k in body["questions"]}, "usage": {"total_input_tokens": 1_000_000}}
    monkeypatch.setattr(dt.DecisionClient, "_post", fake)
    body = lambda i: {"input": str(i), "questions": {"af": {}}}
    c = dt.DecisionClient(tmp_path / "a.jsonl", max_cost=.25, workers=1)
    assert c.ask(body(1)) == c.ask(body(1)) == {"af": .3} and len(sent) == 1
    c.ask(body(2)); c.ask(body(3))                                                       # now at $0.30
    with pytest.raises(dt.DecisionError):
        c.ask(body(4))
    assert dt.DecisionClient(tmp_path / "a.jsonl", max_cost=0).ask(body(2)) == {"af": .3}  # saved: free, even at $0
    assert len(sent) == 3 and "label" not in json.dumps(sent)
