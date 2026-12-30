"""The review agent: Hermes checks whether one ECG report can be trusted before a cardiologist reads it.

Loop inside ONE patient: read the report -> look for contradictions -> measure again -> write a note -> checker -> fix.
It is tested with errors that we plant ourselves, so the right answer is known. 'chest' is deliberately not on the checklist.
"""
import json
import math
import re

import numpy as np

from .agent_findings import NAMES
from .config import FS_HI, LEADS
from .decision_tools import MODEL
from .doctor import guide
from .explain import numbers_in
from .features import r_peaks
from .morphology import _SOS_ST, lead_measures, median_beat, qrs_bounds

L = {n: i for i, n in enumerate(LEADS)}
KINDS = {"clean": "no error", "rate": "wrong heart rate", "axis": "wrong heart axis", "qrs": "wrong QRS width", "arms": "arm cables swapped", "lead": "one loose electrode", "chest": "V2 and V5 swapped (not on the checklist)"}
PROBLEMS = {"rate": "heart_rate", "axis": "axis", "qrs": "qrs_width", "arms": "arm_leads_swapped", "lead": "bad_lead"}


def axis_of(net) -> float:
    return float(np.degrees(np.arctan2(net[L["aVF"]] * 2 / math.sqrt(3), net[L["I"]])))


def turn(a: float, b: float) -> float:
    return abs((a - b + 180) % 360 - 180)


def measure(x: np.ndarray) -> dict | None:
    """Everything the report needs from a (5000, 12) signal."""
    peaks = r_peaks(x.reshape(-1, 5, 12).mean(axis=1), x); m = lead_measures(x, peaks)
    if m is None or len(peaks) < 4:
        return None
    net = m["r_amp"] - m["s_depth"]; rr = np.diff(peaks) / FS_HI
    return {"hr": 60 / rr.mean(), "beats": len(peaks), "peaks": peaks, "axis": axis_of(net), "qrs": float(m["qrs_ms"]), "net": net, "spread": rr.std() / rr.mean(), "m": m}


def clean_enough(x, v) -> bool:
    """Base cases must be free of real problems, or a correct alarm would be counted as a false one."""
    return bool(v and 50 < v["hr"] < 105 and v["spread"] < .08 and 70 <= v["qrs"] <= 160 and v["net"][L["I"]] > .25 and v["net"][L["aVR"]] < -.2 and -60 < v["axis"] < 90 and (v["m"]["r_amp"] + v["m"]["s_depth"] > .3).all()
                and (np.ptp(x, axis=0) < 6).all() and v["m"]["r_amp"][L["V5"]] > v["m"]["r_amp"][L["V2"]] + .4 and v["m"]["s_depth"][L["V2"]] > v["m"]["s_depth"][L["V5"]] + .3)


def plant(x: np.ndarray, kind: str, rng) -> tuple[np.ndarray, dict, dict]:
    """(signal, report values, answer). Cable errors change the signal; the other errors change one number in the report."""
    x, lead = x.copy(), ""
    if kind == "arms":
        x[:, L["I"]] *= -1; x[:, [L["II"], L["III"]]] = x[:, [L["III"], L["II"]]]; x[:, [L["aVR"], L["aVL"]]] = x[:, [L["aVL"], L["aVR"]]]
    elif kind == "chest":
        x[:, [L["V2"], L["V5"]]] = x[:, [L["V5"], L["V2"]]]
    elif kind == "lead":
        lead = str(rng.choice(["V2", "V3", "V4", "V5"])); x[:, L[lead]] = .02 * x[:, L[lead]] + rng.normal(0, .01, len(x))
    v = measure(x); told = {k: v[k] for k in ("hr", "axis", "qrs")}
    if kind == "rate":
        told["hr"] *= 2 if v["hr"] < 80 else .5
    elif kind == "axis":
        told["axis"] = (v["axis"] + 150 + 180) % 360 - 180
    elif kind == "qrs":
        told["qrs"] = v["qrs"] + 60 if v["qrs"] < 115 else v["qrs"] - 55
    return x, {**v, "told": told}, {"kind": kind, "lead": lead, "value": {"rate": v["hr"], "axis": v["axis"], "qrs": v["qrs"]}.get(kind)}


def report(v: dict, finding: str, prob: float, ef: float, xgb: float) -> str:
    m, t = v["m"], v["told"]; rows = "\n".join(f"{n}: R {m['r_amp'][i]:.2f}, S {m['s_depth'][i]:.2f}, ST {m['st_mv'][i]:+.2f}, T {m['t_mv'][i]:+.2f}" for n, i in L.items())
    return (f"Question: {NAMES[finding]}?\nModel probability: {100 * prob:.0f}% (ECGFounder {100 * ef:.0f}%, XGBoost {100 * xgb:.0f}%)\n"
            f"Recording: 10 seconds, {v['beats']} beats found\nHeart rate: {t['hr']:.0f} per minute\nHeart axis: {t['axis']:.0f} degrees\nQRS width: {t['qrs']:.0f} ms\n"
            f"Leads, mV (R = highest, S = deepest point of the QRS):\n{rows}\nWhat doctors look for: {guide()[finding]}")


TOOL = {"name": "look_again", "description": "Measure something again, directly on this patient's ECG signal. Returns numbers only, no judgement.",
        "parameters": {"type": "object", "properties": {"what": {"type": "string", "enum": ["heart_rate", "axis", "qrs_width", "limb_leads", "chest_leads", "lead"], "description": "limb_leads: direction of P wave and QRS in the six limb leads. chest_leads: V1 to V6 side by side. lead: one lead in detail."},
                                                        "lead": {"type": "string", "description": "only for what = lead, for example V3"}}, "required": ["what"]}}


def look_again(x: np.ndarray, args: dict) -> str:
    v = measure(x); m, what = v["m"], args.get("what"); med = median_beat(x, v["peaks"], sos=_SOS_ST); on, off = qrs_bounds(med); base = np.median(med[:, max(on - 20, 0):max(on - 4, 1)], axis=1)
    p = med[:, max(on - 100, 0):on - 20] - base[:, None]; p = p[np.arange(12), np.abs(p).argmax(1)]; noise = np.diff(x, axis=0).std(axis=0); s = lambda i: f"R {m['r_amp'][i]:.2f}, S {m['s_depth'][i]:.2f}, T {m['t_mv'][i]:+.2f}"
    if what == "heart_rate":
        return f"{v['beats']} beats at seconds {', '.join(f'{q / FS_HI:.2f}' for q in v['peaks'])}. Mean distance {60 / v['hr']:.2f} s, which is {v['hr']:.0f} per minute."
    if what == "axis":
        return "QRS net height (R minus S), mV: " + ", ".join(f"{n} {v['net'][L[n]]:+.2f}" for n in LEADS[:6]) + f". Axis from I and aVF: {v['axis']:.0f} degrees."
    if what == "qrs_width":
        return f"On the average beat the QRS starts {(275 - on) * 2} ms before and ends {(off - 275) * 2} ms after the R peak: {v['qrs']:.0f} ms."
    if what == "limb_leads":
        return "\n".join(f"{n}: P wave {p[L[n]]:+.2f}, QRS net {v['net'][L[n]]:+.2f}, T {m['t_mv'][L[n]]:+.2f} mV" for n in LEADS[:6])
    if what == "chest_leads":
        return "\n".join(f"{n}: {s(L[n])} mV" for n in LEADS[6:])
    if what == "lead" and args.get("lead") in L:
        i = L[args["lead"]]; return f"{args['lead']}: {s(i)} mV, P wave {p[i]:+.2f} mV, whole signal ranges over {np.ptp(x[:, i]):.2f} mV, sample-to-sample noise {1000 * noise[i]:.0f} microvolt (other leads: {1000 * np.median(np.delete(noise, i)):.0f})."
    return "Unknown request. Use heart_rate, axis, qrs_width, limb_leads, chest_leads, or lead with a lead name."


CHECKLIST = """Checklist:
1. Heart rate: does it fit the number of beats in 10 seconds?
2. Heart axis: does it fit the QRS directions in I and aVF?
3. QRS width: is it right? A wrong width changes the meaning of many other signs.
4. Arm cables: lead I mostly negative with aVR mostly positive suggests that they were swapped.
5. Electrodes: is one lead almost flat or very different from its neighbours?
6. Anything else that does not fit together."""
SYSTEM = f"""You review automatic ECG reports before a cardiologist reads them. The report may contain ONE technical error (a wrong number or a recording mistake), or none. Many reports are fine.
Unusual values can be real disease. Report a problem only when the facts contradict each other.

{CHECKLIST}

Answer with JSON only:
{{"problem": "none | heart_rate | axis | qrs_width | arm_leads_swapped | bad_lead | other", "lead": "the lead or leads concerned, or empty", "corrected_value": number or null, "reason": "the facts that contradict each other, one sentence",
 "note": "for the cardiologist, at most 70 words: what the models say about the question, the main signs for and against, and whether the report can be trusted"}}"""
WITH_TOOL = "\n\nYou have the tool look_again, which measures again on the signal. Use it for everything on the checklist that matters before you answer. Do not trust a number in the report that you did not check."


def parse(text: str) -> dict:
    m = re.search(r"\{.*\}", text, re.S)
    try:
        d = json.loads(m.group(0)) if m else None
    except json.JSONDecodeError as e:
        raise ValueError(f"the answer is not valid JSON ({e.msg})") from None
    if not isinstance(d, dict) or not isinstance(d.get("note"), str) or d.get("problem") not in ("none", "other", *PROBLEMS.values()):
        raise ValueError("the JSON needs problem (one of the listed words), lead, corrected_value, reason and note")
    c = d.get("corrected_value"); lead = d.get("lead") or ""
    return {"problem": d["problem"], "lead": ", ".join(lead) if isinstance(lead, list) else str(lead), "corrected_value": float(c) if isinstance(c, (int, float)) and not isinstance(c, bool) else None, "reason": str(d.get("reason") or ""), "note": d["note"]}


def problems_with(a: dict, rep: str, looked: list[tuple[dict, str]], ask=None) -> list[str]:
    """The checker. It only compares the answer with the report and with what Hermes measured itself; it does not know the planted error."""
    seen = rep + "\n" + "\n".join(t for _, t in looked); ok = [abs(float(n)) for n in numbers_in(seen)] + [abs(a["corrected_value"] or 0)]
    out = [f"the number {n} in your note is neither in the report nor in your measurements" for n in dict.fromkeys(numbers_in(a["note"])) if not any(abs(abs(float(n)) - k) <= max(.006, .5 * (float(n) == int(float(n)) and k > 5)) for k in ok)]
    did = {q.get("what") for q, _ in looked}
    if missing := [w for w in ("heart_rate", "axis", "qrs_width", "limb_leads", "chest_leads") if w not in did]:
        out.append(f"you did not measure again: {', '.join(missing)}")
    if a["problem"] in ("heart_rate", "axis", "qrs_width") and a["corrected_value"] is None:
        out.append("you report a wrong number but give no corrected_value")
    if ask and looked:
        p = ask({"model": MODEL, "input": f"REPORT\n{rep}\n\nMEASURED AGAIN\n" + "\n".join(t for _, t in looked) + f"\n\nREVIEW\nproblem: {a['problem']} {a['lead']}\nreason: {a['reason']}\nnote: {a['note']}",
                 "questions": {"missed": {"type": "noul", "instructions": "Does the review miss a contradiction between the report and the new measurements?", "criteria": {"true_description": "A number in the report clearly differs from the same thing measured again, and the review does not mention it.",
                                          "false_description": "The report and the new measurements agree, or the review names the difference."}}}})["missed"]
        if p >= .5:
            out.append("the report and your new measurements seem to differ somewhere that your review does not mention")
    return out


def score(a: dict | None, truth: dict) -> dict:
    """found: the right problem. fixed: also the right value (only for wrong numbers). alarm: any problem reported."""
    if a is None:
        return {"found": False, "fixed": False, "alarm": False}
    k = truth["kind"]; words = f"{a['lead']} {a['reason']}"; leads = set(re.findall(r"V[1-6]", words))
    found = {"clean": a["problem"] == "none", "chest": a["problem"] in ("other", "bad_lead") and set(re.findall(r"V[1-6]", truth["lead"] or "V2 V5")) <= leads, "lead": a["problem"] == "bad_lead" and truth["lead"] in a["lead"]}.get(k, a["problem"] == PROBLEMS.get(k))
    c, v = a["corrected_value"], truth["value"]; fixed = found and v is not None and c is not None and {"rate": abs(c - v) <= .05 * v, "axis": turn(c, v) <= 15, "qrs": abs(c - v) <= 12}[k]
    return {"found": bool(found), "fixed": bool(fixed), "alarm": a["problem"] != "none"}


def plant_small(x: np.ndarray, kind: str, stored_axis: float) -> tuple[np.ndarray, dict, dict]:
    """The harder second test: small errors, a new swap, and 'real': the wrong axis our own pipeline stored for this patient."""
    x = x.copy()
    if kind == "chest":
        x[:, [L["V3"], L["V6"]]] = x[:, [L["V6"], L["V3"]]]
    v = measure(x); told = {k: v[k] for k in ("hr", "axis", "qrs")}; base = "axis" if kind == "real" else kind
    if kind == "rate":
        told["hr"] *= 1.2
    elif kind in ("axis", "real"):
        told["axis"] = stored_axis if kind == "real" else (v["axis"] + 50 + 180) % 360 - 180
    elif kind == "qrs":
        told["qrs"] += 30
    return x, {**v, "told": told}, {"kind": base, "group": kind, "lead": "V3, V6" if kind == "chest" else "", "value": {"rate": v["hr"], "axis": v["axis"], "qrs": v["qrs"]}.get(base)}


def code_check(x: np.ndarray, v: dict) -> dict:
    """Plain rules for the errors on the checklist, for comparison with Hermes."""
    t, n = v["told"], v["net"]; size = v["m"]["r_amp"] + v["m"]["s_depth"]; again = measure(x); none = {"lead": "", "corrected_value": None, "reason": "", "note": ""}
    if (size < .15).any():
        return {**none, "problem": "bad_lead", "lead": LEADS[int(size.argmin())]}
    if n[L["I"]] < 0 < n[L["aVR"]]:
        return {**none, "problem": "arm_leads_swapped"}
    for name, bad, value in (("heart_rate", abs(t["hr"] - again["hr"]) > 5, again["hr"]), ("axis", turn(t["axis"], again["axis"]) > 15, again["axis"]), ("qrs_width", abs(t["qrs"] - again["qrs"]) > 12, again["qrs"])):
        if bad:
            return {**none, "problem": name, "corrected_value": value}
    return {**none, "problem": "none"}


def review(rep: str, x: np.ndarray, hermes, ask, say, loop: bool, fixes: int = 2) -> tuple[dict | None, dict]:
    """hermes(message, tool) -> text. loop=False: one answer from the report alone."""
    looked = []

    def tool(args):
        out = look_again(x, args); looked.append((args, out)); say("looked", what=args.get("what", ""), lead=args.get("lead") or "", result=out); return out
    text, a, log = hermes(rep, tool if loop else None), None, []
    for k in range(fixes + 1):
        try:
            a = parse(text); bad = problems_with(a, rep, looked, ask) if loop else []
        except ValueError as e:
            bad = [str(e)]
        if a:
            say("answer", **a)
        if not bad or k == fixes or (not loop and a):
            break
        log.append(bad); say("checker", problems=bad); text = hermes("A checker found possible problems:\n- " + "\n- ".join(bad) + "\nCheck each one, measure again where needed, and send the complete JSON again. Keep what was right.", tool if loop else None)
    return a, {"looked": [q for q, _ in looked], "checker": log}
