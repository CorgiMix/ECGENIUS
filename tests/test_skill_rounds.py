from ecg_guardian import skill_rounds as sr


def row(i, wrong, ok, **k):
    return {"ecg_id": i, "patient": i, "wrong": wrong, "ok": ok, "send": wrong == ok, "chance": 60 if wrong == ok else 20, "reason": "", **k}


def test_rules_get_the_patients_values():
    t = sr.fill("Small `r_v2` counts unless `axis` is left.", {"r_v2": .104, "axis": float("nan")})
    assert "`" not in t and "R wave in V2 (mV) = 0.10" in t and "heart axis (degrees) = not measurable" in t


def test_bad_skills_are_refused():
    assert not sr.problems(["Small `r_v2` counts."])
    assert sr.problems([]) and sr.problems("text") and sr.problems(["a `magic` value"]) and sr.problems(["word " * 60]) and sr.problems(["r"] * 11)


def test_the_check_starts_with_this_rounds_mistakes():
    new = [row(1, True, True), row(2, True, False), row(3, False, False), row(4, False, True)]; earlier = [row(i, True, True) for i in (7, 8, 9)]
    ids = sr.to_check(new, earlier, 5); assert ids[:2] == [2, 3] and len(ids) == 5 and set(ids[2:]) & {7, 8, 9}


def test_pictures_show_both_kinds_of_mistakes():
    m = [row(i, i > 4, False) for i in range(1, 8)]
    assert [q["ecg_id"] for q in sr.pictures(m)] == [3, 4, 6, 7]


def test_page_shows_changes_and_escapes():
    q = {"version": 1, "candidate": 2, "new": [row(1, True, False)], "old_rules": ["a", "b"], "rules": ["a", "<script>"], "changes": ["x"], "before": [row(1, True, False)], "check": [row(1, True, True)], "kept": True}
    t = sr.page({"done": True, "now": "", "spent": 1, "limit": 5, "rounds": [q]})
    assert "<script>" not in t and "Removed:</b> b" in t and "0 of 1 with the old skill, 1 of 1 with the new one" in t
