import json

import numpy as np
import pytest
from test_skill_loop import cases

from ecg_guardian import skill_set as ss, skill_team as st


def reply(*names, **more):
    return "lesson: test\n```json\n" + json.dumps([{"name": n, "question": "q?", "guidance": "look", "yes": "y", "no": "n", **more} for n in names]) + "\n```"


def test_bad_skills_are_refused():
    assert [s["name"] for s in ss.read_skills(reply("a", "a", "used", "c"), {"used"}, 5)[1]] == ["a", "c"]
    for bad in ("nothing", "```json\n[{]\n```", reply("a", guidance="trust XGBoost"), reply("a", guidance="w " * 200)):
        _, good, why = ss.read_skills(bad, set(), 5); assert not good and why


@pytest.mark.parametrize("helps", [True, False])
def test_set_keeps_useful_skills_and_corrects(helps):
    d = st.repair(cases()); rng = np.random.default_rng(3); d["base"] = np.where(d.y == 1, .5, -.5) + rng.normal(size=len(d)); d["prob"] = 1 / (1 + np.exp(-d.base)); told, now = [], {"d": d}
    def judge(bodies, tick):
        x = now["d"]; p = lambda z: 1 / (1 + np.exp(-z)); names = list(bodies[0]["questions"]); assert len(bodies) == len(x) and "XGBoost" not in bodies[0]["input"]
        A = {n: p((1.2 if helps and n == "good2" else -1.2 if helps and n == "lookalike" else 0) * (2 * x.y.values - 1) + rng.normal(size=len(x))) for n in names}; return [{n: A[n][i] for n in names} for i in range(len(x))]
    def hermes(k, msg):
        told.append(msg); return reply("lookalike", "copy", "noise") if k == 1 else reply("good2", "noise2")
    r = ss.improve("lafb", d, dict.fromkeys(range(600), 3), judge, hermes, lambda *a, **k: None, rounds=2); assert "RESULTS OF ROUND 1" in told[1]
    if helps:
        assert {"lookalike", "good2"} <= set(r["kept"])
    d9 = st.repair(cases(seed=9)).assign(ecg_id=np.arange(600)); d9["base"] = np.where(d9.y == 1, .5, -.5) + rng.normal(size=600); now["d"] = d9
    f = ss.final_check("lafb", r, d, d9, dict.fromkeys(range(600), 3), judge, lambda *a, **k: None)["rows"]["After self-correction"]["together"]
    assert (f["better_in"] > .99) if helps else f["gain"] < .01
