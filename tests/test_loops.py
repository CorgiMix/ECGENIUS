import json

import numpy as np
import pandas as pd
import pytest

from ecg_guardian import explain as ex, rules
from ecg_guardian.agent_findings import FINDINGS

F = {"leads": None, "rhythm": {"hr": 64.2, "p_cons": .861, "irregularity": .02}, "morph": {"pr_ms": 204.0}}
NOTE = {"for": "PR is 204, just above 200.", "against": "Only 9 of 50 similar ECGs had it.", "conclusion": "Unlikely at 18%.", "look_at": "P waves in V1-V3."}


def test_evidence_and_number_check():
    facts = ex.evidence(F, "avb1", .18, 9)
    assert "204, limit 200, just above" in facts and "18% (unlikely)" in facts and "9 of 50" in facts
    assert ex.check_numbers(NOTE, facts, "avb1") == []
    assert ex.check_numbers({**NOTE, "for": "PR is 214."}, facts, "avb1") == ["the number 214 is not in the evidence"]


def test_parse_wants_exactly_the_findings():
    assert ex.parse("```json\n" + json.dumps({"avb1": NOTE}) + "\n```", ["avb1"])["avb1"] == NOTE
    for bad in ("no json", json.dumps({"lvh": NOTE}), json.dumps({"avb1": {"for": "x"}})):
        with pytest.raises(ValueError):
            ex.parse(bad, ["avb1"])


def test_planted_errors_change_the_note():
    assert all(ex.plant(NOTE, k, .18, 0) != NOTE for k in ex.QUESTIONS)
    assert set(ex.check_request(NOTE, "facts")["questions"]) == set(ex.QUESTIONS) and all(f in ex.SYSTEM for f in FINDINGS)


def table(n=1600, seed=0):
    rng = np.random.default_rng(seed); d = pd.DataFrame({v: rng.normal(size=n) for v in rules.VARIABLES}); base = rng.normal(-1, 1, n)
    d["y"] = (rng.random(n) < 1 / (1 + np.exp(-(base + 1.2 * d.age)))).astype(float)
    return d.assign(base=base, patient=np.arange(n), shown=np.arange(n) % 2 == 0)


def test_the_gate_keeps_a_useful_rule_and_rejects_noise():
    d = table()
    assert rules.gate(d, "age * 2")["kept"] and rules.test_on_shown(d, "age")["error_with_rule"] < rules.test_on_shown(d, "age")["error_now"]
    assert not rules.gate(d, "R_V1")["kept"]


def test_only_plain_formulas_are_run():
    d = table(50)
    assert np.allclose(rules.evaluate_rule("where(age > 0, max(R_V1, 0), 0) * (female < 1)", d), np.where(d.age > 0, np.maximum(d.R_V1, 0), 0) * (d.female < 1))
    for bad in ("__import__('os')", "age.values", "y", "base", "patient", "1 + 1", "age if 1 else 2", "[age][0]", "'a' * 9"):
        with pytest.raises(rules.RuleError):
            rules.evaluate_rule(bad, d)
