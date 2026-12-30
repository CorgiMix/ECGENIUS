import numpy as np
import pytest
from test_skill_loop import SKILLS, cases

from ecg_guardian import skill_loop as sl, skill_team as st


def three(old, words):
    return "\n\n".join(f"idea: idea {w}\n```markdown\n{old.strip()}\n- {w}\n```" for w in words)


def test_reader_never_sees_scores_or_label():
    for f in sl.FACTS:
        t = sl.facts(next(st.repair(cases(5)).itertuples()), f, 7, scores=False).lower()
        assert not any(w in t for w in ("ecgfounder", "xgboost", "probability", "models compared"))


def test_repaired_axis():
    d = cases(2).assign(R_I=[.99, 1.0], S_I=[.1, 0], R_aVF=[.1, 0], S_aVF=[.8, 0]); assert np.allclose(st.repair(d).axis_deg, [-42.2, 0], atol=.1)


def test_versions_that_name_the_models_are_refused():
    good, bad = st.read_versions(three(SKILLS["lafb"], ["a", "trust ECGFounder", "c"]), SKILLS["lafb"]); assert [i for i, _ in good] == ["idea a", "idea c"] and len(bad) == 1


@pytest.mark.parametrize("helps", [True, False])
def test_kept_only_when_it_adds_to_our_probability(helps):
    d = st.repair(cases()); rng = np.random.default_rng(1); y = dict(zip(d.ecg_id, d.y)); now, told, events = {}, [], []
    d["base"] = np.where(d.y == 1, .6, -.6) + rng.normal(size=len(d)); d["prob"] = 1 / (1 + np.exp(-d.base)); b = dict(zip(d.ecg_id, d.base)); L, T = d[d.shown].ecg_id.tolist(), d[~d.shown].ecg_id.tolist()
    def judge(bodies, tick):   # GOOD: new information. Otherwise a copy of our probability: a strong reader that adds nothing
        good = helps and "GOOD" in bodies[0]["input"]; ids = now["ids"]; z = [(1.5 * (2 * y[i] - 1) if good else b[i]) + rng.normal(0, .8) for i in ids]; return 1 / (1 + np.exp(-np.array(z)))
    def say(f, kind, **x):
        events.append(kind)
        if kind == "judging":
            now["ids"] = L if x["where"] == "learn" else T
    def hermes(k, msg):
        told.append(msg); return three(SKILLS["lafb"], [f"x{k}", f"GOOD {k}", f"z{k}"])
    r = st.improve("lafb", d, dict.fromkeys(range(600), 3), SKILLS["lafb"], judge, hermes, say, rounds=2)
    assert r["history"][0]["kept"] == helps and len(r["answers"]["final"]) == 600 and "1B: reader alone" in told[1]
    if helps:
        assert r["history"][0]["picked"] == "1B" and "GOOD" in r["final"]
