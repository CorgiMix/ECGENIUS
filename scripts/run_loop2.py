"""Loop 2, one round: per disease Hermes studies mistakes, tests formulas on the shown patients and proposes one rule.
The rule is then measured once on patients Hermes never saw (ecg_guardian/rules.py). Fold 8 only.

Usage: .venv/Scripts/python.exe scripts/run_loop2.py --max-cost 0.60      Output: results/loops/rules.json, rule_tests.jsonl
"""
import argparse
import json
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from ecg_guardian import rules  # noqa: E402
from ecg_guardian.agent_findings import NAMES  # noqa: E402
from ecg_guardian.config import LEADS, RESULTS_DIR  # noqa: E402
from ecg_guardian.doctor import SIMILAR_BY, guide  # noqa: E402
from ecg_guardian.hermes import Hermes  # noqa: E402

OUT = RESULTS_DIR / "loops"; TESTS = 8; DISEASES = ("lvh", "std", "isch", "imi", "asmi", "lafb")     # enough cases in both halves; fixed beforehand
SYSTEM = f"""You improve an ECG system by finding rules that it misses. It gives each ECG a probability for one disease, from two trained models.
You see some of its worst mistakes with the cardiologist's answer. Find ONE formula that adds information the probability does not have yet.

Your tool test_rule scores a formula on the shown patients. The formula is added to the current probability with a learned weight, so its size does not matter,
only its order. The error must go down: compare error_with_rule with error_now. You have {TESTS} tests. Afterwards your rule is measured on patients you never saw.
Prefer simple formulas with a medical reason. A rule fitted to a few cases will fail there. Proposing no rule is a good answer when nothing helps.

Formulas use + - * / comparisons (1 or 0) and max, min, abs, where(condition, a, b). To say "and", multiply comparisons.
Variables, in mV, ms, degrees or counts:
- per lead ({', '.join(LEADS)}), for example R_aVL: R_ R wave height, S_ S wave depth (positive), Q_ Q wave depth, Qms_ Q wave duration, ST_ level 60 ms after the QRS, T_ T wave height (negative = upside down)
- whole ECG: {', '.join(rules.WHOLE)}
- patient: age, female (1 or 0). The two models have never seen age or sex.

When you are finished, end with one line and nothing after it:
final_rule: <formula>      or      final_rule: none
Before that line, give the medical reason in one or two sentences."""


def mistakes(s, f) -> str:
    cols = [k for k in SIMILAR_BY[f] if k in rules.WHOLE]; lead = [f"{a}_{b}" for a, b in (("R", "aVL"), ("S", "V3"), ("R", "V5"), ("S", "V1"), ("ST", "V5"), ("T", "V5"), ("T", "I"), ("Qms", "aVF"), ("R", "V2"), ("R", "V3"))]
    rows = [("missed", s[s.y == 1].nsmallest(6, "prob")), ("false alarm", s[s.y == 0].nlargest(6, "prob"))]; cols = list(dict.fromkeys([*cols, "age", "female", *lead]))
    return "\n".join(f"{kind}: probability {r.prob:.2f}, cardiologist says {'present' if r.y else 'absent'}; " + ", ".join(f"{c} {getattr(r, c):.2f}" for c in cols) for kind, x in rows for r in x.itertuples())


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--max-cost", type=float, required=True); a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True); t0, d, log = time.time(), rules.load_cases(), []

    def work(f):
        x = d[d.finding == f]; s = x[x.shown]; h, tests = Hermes(OUT / f"worker_loop2_{f}.log"), []

        def test(args):
            if len(tests) >= TESTS:
                return {"error": "no tests left: give your final_rule now"}
            formula = str(args.get("formula", ""))
            try:
                r = rules.test_on_shown(x, formula)
            except rules.RuleError as e:
                return {"error": str(e)}
            tests.append({"finding": f, "formula": formula, **r}); return {**r, "tests_left": TESTS - len(tests)}

        try:
            text = h.ask(f, f"Disease: {NAMES[f]}\nReading guide: {guide()[f]}\nShown patients: {len(s)} unclear cases, {int(s.y.sum())} with the disease.\n\nWorst mistakes:\n{mistakes(s, f)}",
                         system=SYSTEM, tool=test)
        finally:
            h.close()
        m = re.findall(r"final_rule\s*:\s*(.+)", text); rule = m[-1].strip().strip("`* ") if m else "none"
        r = {"finding": f, "rule": rule, "answer": text, "tests": len(tests), "cost_usd": h.total, "tokens": h.tokens}
        if rule.lower() != "none":
            try:
                r |= {"shown": rules.test_on_shown(x, rule), "gate": rules.gate(x, rule)}
            except rules.RuleError as e:
                r["error"] = str(e)
        log.extend(tests); g = r.get("gate")
        print(f"{f}: {len(tests)} tests, ${h.total:.3f}, {time.time() - t0:.0f} s, rule: {rule}" + (f"\n   new patients: AUROC {g['auroc_now']:.3f} -> {g['auroc_with_rule']:.3f}, error drop {g['gain']:+.4f} [{g['lo']:+.4f}, {g['hi']:+.4f}] {'KEPT' if g['kept'] else 'REJECTED'}" if g else ""), flush=True)
        return r

    done, cost = [], 0.0
    for k in range(0, len(DISEASES), 3):                    # three at a time, so the cost limit can stop the second group
        if cost >= a.max_cost * 0.6:
            print("cost limit: the remaining diseases were not run"); break
        with ThreadPoolExecutor(3) as pool:
            done += pool.map(work, DISEASES[k:k + 3])
        cost = sum(r["cost_usd"] for r in done)
    (OUT / "rules.json").write_text(json.dumps(done, indent=1, default=float), encoding="utf-8")
    (OUT / "rule_tests.jsonl").write_text("\n".join(json.dumps(r, default=float) for r in log) + "\n", encoding="utf-8"); print(f"total ${cost:.3f}")


if __name__ == "__main__":
    main()
