import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import run_better_prompt as bp  # noqa: E402

LESSON = {"lesson": "Look at V1.", "says": False, "wrong": True}


def test_skill_rules_carry_the_patients_values():
    rules = bp.skill_items("asmi", {"as_q": 1, "r_v2v3": 2.411, "qrs_ms": float("nan")})
    assert len(rules) == 5 and not any("`" in r or "not_sure" in r for r in rules)
    assert "= 1" in rules[0] and "2.41" in rules[1] and "not measurable" in rules[3]


def test_every_item_is_asked_and_only_the_full_version_has_skill_and_lessons():
    full = bp.items("std", {"st_min": -.045, "st_dep_n": 0}, [LESSON, LESSON])
    assert bp.asked(full) == ["G1", "G2", "G3", "S1", "S2", "S3", "S4", "L1", "L2"]
    assert bp.asked(bp.OWN) == ["G1", "G2", "G3"]


def test_the_code_decides_at_the_limit():
    assert bp.right({"chance": 50}, True) and not bp.right({"chance": 49}, True) and bp.right({"chance": 49}, False)
