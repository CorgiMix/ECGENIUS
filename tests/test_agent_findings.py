"""The Hermes agent must use the same 17 findings everywhere. No key, no network, no data needed."""
import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from ecg_guardian import decision
from ecg_guardian.agent_findings import FINDINGS, MEASUREMENTS, QUESTIONS, label

ROOT = Path(__file__).resolve().parent.parent


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, ROOT / path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_17_findings_each_with_a_question_and_a_label():
    assert len(FINDINGS) == 17 and set(QUESTIONS) == set(FINDINGS)
    assert all(label({}, f) == 0 for f in FINDINGS)
    assert label({"AFIB": 0.0}, "af") == 1
    assert np.isnan(label({"IMI": 15.0}, "imi"))          # cardiologist unsure: not used


def test_request_leaves_out_missing_ecgfounder_values():
    m = {k: 1.0 for k in MEASUREMENTS}
    assert "ECGFounder" not in decision.build_body(m, None)["input"]
    body = decision.build_body(m, {f: 0.3 for f in FINDINGS})
    assert "ECGFounder" in body["input"] and set(body["questions"]) == set(FINDINGS)


def test_small_folds_use_what_there_is():
    pre = load("scripts/precompute.py", "precompute")
    rows = pd.DataFrame({"scp_codes": [{"AFIB": 0.0}] * 3 + [{}] * 20})
    ids = pre.draw_sample(rows, "af", 5, 10, 42)
    assert len(ids) == len(set(ids)) == 13 and sum(i < 3 for i in ids) == 3


def test_plugin_returns_all_findings_and_refuses_gaps(tmp_path, monkeypatch):
    rows = [{"ecg_id": e, "finding": f, "ecgfounder_prob": 0.2, "decide_prob": 0.4} for e in (1, 2) for f in FINDINGS]
    cache = tmp_path / "cache.json"
    monkeypatch.setenv("ECG_CACHE_PATH", str(cache))
    monkeypatch.setenv("ECG_SESSION_ID", "1")
    cache.write_text(json.dumps(rows))
    plugin = load("scripts/ecg_tools_plugin/ecg_plugin_tools.py", "plugin_ok")
    assert set(plugin.ecgfounder(1)) == set(FINDINGS) and plugin.decide(1, "lvh") == 0.4
    assert "error" in plugin.ecgfounder(2)                # another ECG is refused
    cache.write_text(json.dumps(rows[:-1]))
    with pytest.raises(ValueError):
        load("scripts/ecg_tools_plugin/ecg_plugin_tools.py", "plugin_gap")
