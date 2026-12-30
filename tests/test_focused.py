import json

import numpy as np

from ecg_guardian import decision_tools as dt, focused as fo
from ecg_guardian.agent_findings import FINDINGS

ECG = {"leads": None, "rhythm": {"hr": 58, "p_cons": .9, "irregularity": .02}, "morph": {"pr_ms": 204.0, "axis_deg": -60.0}}


def test_levels_are_compared_in_code():
    assert [fo.level(v, 200, 8) for v in (150, 190, 196, 204, 212, 260)] == [
        "far below the limit", "clearly below the limit", "just below the limit", "just above the limit", "clearly above the limit", "far above the limit"]
    assert fo.level(None, 1, 1) == fo.level(float("nan"), 1, 1) == "cannot be measured"


def test_each_request_holds_one_finding_and_only_its_facts():
    for f in FINDINGS:
        b = fo.focused_request(ECG, f, .3)
        assert list(b["questions"]) == [f] and b["input"].count("\n") == len(fo.FACTS[f]) + 1
    text = json.dumps(fo.focused_request(ECG, "avb1"))
    assert "just above" in text and "204" not in text and "axis" not in text
    assert "clearly above" in json.dumps(fo.focused_request(ECG, "lafb"))            # -60 is further left than -45


def test_zoom_picture_and_checks():
    x = np.random.default_rng(0).normal(0, .1, (5000, 12))
    assert dt.draw_ecg(x, ("V1", "V6"), 4)[:4] == b"\x89PNG"
    assert abs(fo.combine_checks({"a": .9, "b": .1}) - .5) < 1e-9 and fo.combine_checks({"a": .9, "b": .8}) > .8
