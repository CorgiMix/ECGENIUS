"""The learning loop of the checking agent: answer -> hear the cardiologist's answer -> write down what was missed -> check the lessons -> next patients.

The true label plays the cardiologist. A lesson is checked on earlier patients WITHOUT the lesson and picture that came from that same patient,
so Hermes can never recognise an answer. Lessons that make things worse are thrown out.
"""
import html
import json

from .agent_findings import NAMES

LEARN = """

After the examples you may see lessons from your own earlier mistakes: the picture, what you answered, the cardiologist's answer and what you learned. Use a lesson only when this patient really resembles it.
Work economically: first decide which measurements could change your mind, and ask for them together."""
FEEDBACK = """The cardiologist has now read this ECG: {finding} is {truth}. So the models' answer was {verdict}, and your decision ({decision}) was a mistake.
Look at this patient's picture again, now that you know the answer, and compare it with the examples. What did you miss, or what did you give too much weight?
Write one lesson that would help with OTHER patients: a sign you can see or measure, and how much it should count. Do not write about how often the models are right, and do not write numbers that only fit this patient. If the picture really gives no hint, say so honestly.
Answer with JSON only: {{"missed": "one sentence about this patient", "lesson": "at most 40 words, or an empty string if there is nothing to learn"}}"""


def is_right(row: dict) -> bool:
    return row["send"] == row["wrong"]


def brier(rows: list[dict]) -> float:
    return sum((r["chance"] / 100 - r["wrong"]) ** 2 for r in rows) / len(rows)


def lessons_from(rows: list[dict]) -> list[dict]:
    return [{k: r[k] for k in ("ecg_id", "patient", "finding", "says", "wrong", "send", "missed", "lesson")} for r in rows if not is_right(r) and r.get("lesson")]


def without(lessons: list[dict], patient) -> list[dict]:
    return [q for q in lessons if q["patient"] != patient]


def keep(before: list[dict], after: list[dict]) -> bool:
    """Same patients with and without lessons: more right decisions, or as many with better probabilities."""
    old = {r["ecg_id"]: r for r in before}; pairs = [(old[r["ecg_id"]], r) for r in after if r["ecg_id"] in old]
    if not pairs or len(pairs) < len(before):
        return False                                                                         # an unfinished check proves nothing
    a, b = sum(is_right(x) for x, _ in pairs), sum(is_right(y) for _, y in pairs)
    return b > a or (b == a and brier([y for _, y in pairs]) < brier([x for x, _ in pairs]))


def lesson_text(k: int, q: dict) -> str:
    return (f"YOUR EARLIER MISTAKE {k}. The models said {'YES' if q['says'] else 'NO'}, you {'sent it to the cardiologist' if q['send'] else 'let it through'}. The cardiologist: the models were {'WRONG' if q['wrong'] else 'RIGHT'}. "
            f"What you missed: {q['missed']} Lesson: {q['lesson']}")


def page(state: dict) -> str:
    e = html.escape; out = []
    for f, s in state["findings"].items():
        body = ""
        for title, key in (("Round 1: new patients, no lessons yet", "round1"), ("Check: the same patients again, with lessons from the others", "check"), ("Round 2: new patients, with the lessons that were kept", "round2")):
            rows = s.get(key) or []
            if rows:
                body += f"<h3>{title}: {sum(map(is_right, rows))} of {len(rows)} right</h3><div class=scroll><table><tr><th>ECG<th>Models said<th>Truth<th>Hermes<th>Its reason, and what it learned</tr>" + "".join(
                    f"<tr><td>{r['ecg_id']}<td>{'yes' if r['says'] else 'no'}<td>models {'wrong' if r['wrong'] else 'right'}<td><b class={'ok' if is_right(r) else 'bad'}>{'✓' if is_right(r) else '✗'} {'held back' if r['send'] else 'let through'}</b><br>{r['chance']:.0f}% suspicious<td>{e(r['reason'])}"
                    + (f"<p class=lesson><b>Lesson:</b> {e(r['lesson'])}</p>" if r.get("lesson") and key != "check" else "") for r in rows) + "</table></div>"
            if key == "check" and s.get("kept") is not None:
                body += f"<p class=verdict>{'Lessons kept.' if s['kept'] else 'Lessons thrown out: they did not help on these patients.'}</p>"
        out.append(f"<section><h2>{e(NAMES[f])}</h2>{body or '<p>Waiting</p>'}</section>")
    return f"""<!doctype html><html lang=en><meta charset=utf-8><meta name=viewport content="width=device-width">{'' if state['done'] else '<meta http-equiv=refresh content=10>'}<title>Learning loop</title><style>
:root{{color-scheme:light dark;--bg:#fff;--ink:#191919;--ink2:#666;--line:#e3e3e3;--card:#f4f6fa}}@media(prefers-color-scheme:dark){{:root{{--bg:#191919;--ink:#efefef;--ink2:#9c9c9c;--line:#333;--card:#23272e}}}}body{{background:var(--bg);color:var(--ink);font:15px/1.5 system-ui,sans-serif;max-width:1000px;margin:0 auto;padding:24px 20px 60px}}h1{{font-size:26px;margin:0}}h2{{margin:36px 0 0;font-size:21px}}h2:first-letter{{text-transform:uppercase}}h3{{font-size:16px;margin:18px 0 6px}}.sub{{color:var(--ink2)}}
table{{border-collapse:collapse;width:100%}}th,td{{text-align:left;vertical-align:top;padding:8px 12px 8px 0;border-bottom:1px solid var(--line)}}td:nth-child(-n+4){{white-space:nowrap}}.lesson{{background:var(--card);border-radius:6px;padding:8px 12px;margin:8px 0 0}}.verdict{{font-weight:600}}.scroll{{overflow-x:auto}}</style>
<h1>Learning loop</h1><p class=sub>{'Finished.' if state['done'] else 'Running: ' + e(state['now'])} Spent ${state['spent']:.2f} of ${state['limit']:.2f}. In this exercise half of the models' answers are wrong on purpose.</p>{''.join(out)}</html>"""


def save(state: dict, folder):
    (folder / "loop.json").write_text(json.dumps(state, indent=1), encoding="utf-8"); (folder / "loop.html").write_text(page(state), encoding="utf-8")
