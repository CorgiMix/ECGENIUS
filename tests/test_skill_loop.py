import numpy as np
import pandas as pd
import pytest

from ecg_guardian import rules, skill_loop as sl
from ecg_guardian.config import PROJECT_DIR

SKILLS = {f: (PROJECT_DIR / "skills" / f / "SKILL.md").read_text(encoding="utf-8") for f in sl.FACTS}


def cases(n=600, seed=0):
    rng = np.random.default_rng(seed); d = pd.DataFrame({v: rng.normal(size=n) for v in rules.VARIABLES}); y = (rng.random(n) < .4).astype(float)
    return d.assign(y=y, age=60.0, female=0.0, ecg_id=np.arange(n), patient=np.arange(n), shown=np.arange(n) % 2 == 0, prob=.3, base=0.0, ecgfounder=.2, xgboost=.6)


def answer(old, line):
    return f"idea: test\n```markdown\n{old.strip()}\n{line}\n```"


def test_patient_text_never_has_the_label_and_uses_the_skill_names():
    r = next(cases(5).itertuples())
    for f, skill in SKILLS.items():
        t = sl.facts(r, f, 7); names = [w for w in __import__("re").findall(r"`(\w+)`", skill)]
        assert "XGBoost is much higher" in t and "present" not in t.lower() and all(f"{n} (" in t for n in names)


def test_only_a_complete_changed_skill_is_accepted():
    old = SKILLS["lafb"]; idea, new = sl.read_answer(answer(old, "- one more line"), old); assert idea == "test" and new.endswith("- one more line\n")
    for bad in ("nothing", answer(old, ""), answer(old, "word " * 400), answer(old.replace("name: lafb", "name: x"), "- y")):
        with pytest.raises(ValueError):
            sl.read_answer(bad, old)


@pytest.mark.parametrize("helps", [True, False])
def test_loop_keeps_only_a_better_skill_and_tells_hermes(helps):
    d, rng, told, events = cases(), np.random.default_rng(1), [], []; truth = dict(zip(d.ecg_id, d.y)); order = {}
    def judge(bodies, tick):
        good = helps and "GOOD" in bodies[0]["input"]; ids = order["now"]; tick(len(ids))
        return [np.clip(.5 + (.25 * (2 * truth[i] - 1) if good else 0) + rng.normal(0, .15), .01, .99) for i in ids]
    L, T = d[d.shown].ecg_id.tolist(), d[~d.shown].ecg_id.tolist()
    def say(f, kind, **x):
        events.append(kind); order.update({"now": L if x["where"] == "learn" else T} if kind == "judging" else {})
    def hermes(msg):
        told.append(msg); return answer(SKILLS["lafb"], f"- GOOD {len(told)}")
    out = sl.improve("lafb", d, dict.fromkeys(range(600), 3), SKILLS["lafb"], judge, hermes, say, rounds=2)
    assert out["history"][0]["kept"] == helps and ("KEPT" if helps else "REJECTED") in told[1] and out["version"] >= (1 if helps else 0)
    assert events.count("verdict") == 2 and all("PATIENT" not in t.split("Patients read")[0] for t in told)
    if not helps:
        assert out["final"] == SKILLS["lafb"]
