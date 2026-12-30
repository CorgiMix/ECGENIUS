from ecg_guardian import learning as ln


def row(i, wrong, send, chance, **k):
    return {"ecg_id": i, "patient": i, "finding": "asmi", "says": False, "wrong": wrong, "send": send, "chance": chance, "reason": "", **k}


def test_lessons_come_only_from_mistakes():
    rows = [row(1, True, True, 80, missed="", lesson="x"), row(2, False, True, 70, missed="m", lesson="trust it"), row(3, True, False, 5, missed="m", lesson="")]
    assert [q["ecg_id"] for q in ln.lessons_from(rows)] == [2]


def test_a_patient_never_sees_its_own_lesson():
    lessons = ln.lessons_from([row(i, False, True, 70, missed="m", lesson="l") for i in (1, 2, 3)])
    assert [q["patient"] for q in ln.without(lessons, 2.0)] == [1, 3]


def test_lessons_are_kept_only_when_they_help():
    before = [row(1, True, True, 60), row(2, False, True, 60)]
    assert ln.keep(before, [row(1, True, True, 60), row(2, False, False, 20)])          # one more right
    assert ln.keep(before, [row(1, True, True, 80), row(2, False, True, 60)])           # as many, better probabilities
    assert not ln.keep(before, before)
    assert not ln.keep(before, [row(1, True, False, 10), row(2, False, True, 60)])
    assert not ln.keep(before, [row(1, True, True, 90)])                                # unfinished check


def test_page_escapes_what_hermes_writes():
    s = {"done": True, "now": "", "spent": 1, "limit": 5, "findings": {"asmi": {"round1": [row(1, False, True, 70, lesson="<script>")]}}}
    assert "<script>" not in ln.page(s) and "0 of 1 right" in ln.page(s)
