import json

import numpy as np
import pytest

from ecg_guardian import review as rv
from ecg_guardian.config import LEADS


def ecg(rate=70):
    """A simple synthetic 12-lead ECG with a normal axis and normal chest leads."""
    t = np.arange(5000) / 500; g = lambda c, w: sum(np.exp(-((t - b - c) / w) ** 2) for b in np.arange(.6, 9.6, 60 / rate)); I, F = (g(0, .012) * r - g(.035, .012) * s + g(-.16, .025) * .12 + g(.28, .05) * .3 for r, s in ((.9, .1), (.6, .1)))
    II = F + I / 2; x = np.zeros((5000, 12)); x[:, 0], x[:, 1], x[:, 2], x[:, 3], x[:, 4], x[:, 5] = I, II, II - I, -(I + II) / 2, I - II / 2, F
    for j, (r, s) in enumerate(((.2, 1.0), (.3, 1.4), (.6, 1.0), (1.2, .6), (1.4, .2), (1.1, .1))):
        x[:, 6 + j] = g(0, .012) * r - g(.035, .012) * s + g(-.16, .025) * .08 + g(.28, .05) * .35
    return (x + np.random.default_rng(0).normal(0, .004, x.shape)).astype(np.float32)


@pytest.mark.parametrize("kind", rv.KINDS)
def test_planted_errors_are_real_and_scored(kind):
    x, v, truth = rv.plant(ecg(), kind, np.random.default_rng(1)); found = rv.score(rv.code_check(x, v), truth)
    assert found["found"] == (kind != "chest") and found["alarm"] == (kind not in ("clean", "chest"))
    if kind in ("rate", "axis", "qrs"):
        assert found["fixed"]
    rep = rv.report(v, "lafb", .4, .3, .6); assert not any(w in rep.lower() for w in ("swap", "error", "planted")) and all(f"{n}: R" in rep for n in LEADS)
    assert all(len(rv.look_again(x, {"what": w, "lead": "V3"})) > 20 for w in rv.TOOL["parameters"]["properties"]["what"]["enum"])


def test_chest_swap_needs_both_leads():
    a = {"problem": "other", "lead": "V2, V5", "corrected_value": None, "reason": "", "note": ""}; t = {"kind": "chest", "lead": "", "value": None}
    assert rv.score(a, t)["found"] and not rv.score({**a, "lead": "V2"}, t)["found"]


def test_loop_measures_checks_and_fixes():
    x, v, truth = rv.plant(ecg(), "qrs", np.random.default_rng(1)); told = []; say = lambda *a, **k: None; ans = lambda p, c, note: json.dumps({"problem": p, "lead": "", "corrected_value": c, "reason": "r", "note": note})
    def hermes(msg, tool):
        told.append(msg)
        if len(told) == 1:
            return ans("none", None, "Fine, 999 ms.")
        [tool({"what": w}) for w in ("heart_rate", "axis", "qrs_width", "limb_leads", "chest_leads")]; return ans("qrs_width", round(truth["value"]), "The width was wrong.")
    a, log = rv.review(rv.report(v, "lafb", .4, .3, .6), x, hermes, lambda body: {"missed": .1}, say, loop=True)
    assert "999" in told[1] and "did not measure" in told[1] and rv.score(a, truth)["fixed"] and len(log["checker"]) == 1
