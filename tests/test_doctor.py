import json

import numpy as np

from ecg_guardian import doctor
from ecg_guardian.agent_findings import FINDINGS, MEASUREMENTS


def ecg(pr):
    return {"leads": None, "rhythm": {"hr": 70, "p_cons": .9, "irregularity": .02}, "morph": {"pr_ms": pr}}


def test_guide_covers_every_finding_and_names_a_source():
    raw = json.loads((doctor.PROJECT_DIR / "knowledge/doctor_guide.json").read_text(encoding="utf-8"))
    assert all(raw[f]["guide"] and raw[f]["source"] for f in FINDINGS) and set(doctor.SIMILAR_BY) == set(FINDINGS)


def test_memory_finds_the_similar_ecgs():
    prs = np.r_[np.full(300, 150.), np.full(100, 260.)]
    m = doctor.Memory([ecg(p) for p in prs], {f: (prs > 200).astype(float) for f in FINDINGS})
    assert m.look_up(ecg(255.))["avb1"] == (50, .25) and m.look_up(ecg(155.))["avb1"][0] == 0


def test_request_has_guidance_and_only_mentions_past_ecgs_when_given():
    values = dict.fromkeys(MEASUREMENTS, 1)
    plain = doctor.request(values); full = doctor.request(values, {f: (7, .1) for f in FINDINGS})
    assert set(plain["questions"]) == set(FINDINGS)
    assert "Past ECGs" not in json.dumps(plain) and "reported" in full["questions"]["af"]["instructions"]
