"""Decision 2 used the way its documentation asks: one request per finding, holding only what that question needs.

  focused       the finding's own measurements, already compared with their limits in code ("just above the limit")
  focused_past  the same + how often cardiologists reported the finding in the most similar past ECGs, in words
  zoom          an enlarged picture of only the leads that matter, with small visual checks; code combines the answers
Rules followed (https://aistudio.google.com/docs/decisions-api#best-practices): compare numbers in code, send only the
fields the question needs, keep each question to one decision, combine answers in code.
"""
import base64
import math

import numpy as np

from .agent_findings import FINDINGS, NAMES
from .decision_tools import LOOK_FOR, MODEL
from .doctor import flat

# name of the fact: (measurement, limit, size of one step away from the limit)
_P = ("P waves the same before every beat", "p_cons", .5, .15)
_IRR = ("Variation between beats", "irregularity", .10, .04)
_QRS = ("QRS width", "qrs_ms", 120, 8)
_SOK = ("QRS voltage", "sokolow", 3.5, .4)
_STN = ("Number of leads with low ST", "st_dep_n", 1.5, 1)
_ST = ("Depth of the lowest ST segment", "st_low", .05, .025)
_TN = ("Number of leads with upside-down T waves", "t_inv_n", 1.5, 1)
_RV = ("R wave height in V2 and V3", "r_v2v3", .7, .25)
FACTS = {
    "af": (_IRR, _P, ("Part of the variation explained by early beats", "explained", .5, .2)),
    "pvc": (("Number of early beats", "n_early", .5, 1), ("Likeness of early beats to normal beats", "early_sim", .75, .12)),
    "pac": (("Number of early beats", "n_early", .5, 1), ("Likeness of early beats to normal beats", "early_sim", .75, .12), _P),
    "brady": (("Heart rate compared with 60 per minute", "hr", 60, 3), _P),
    "tachy": (("Heart rate compared with 100 per minute", "hr", 100, 4), _P, _IRR),
    "sinus_arrhythmia": (_IRR, _P, ("Part of the variation explained by early beats", "explained", .5, .2)),
    "clbbb": (_QRS, ("Upward direction of V1", "v1_net", 0, .25), ("Small q wave in I", "i_q", .04, .03), ("Small q wave in V6", "v6_q", .04, .03)),
    "crbbb": (_QRS, ("Late upward peak in V1", "v1_late_r", .10, .05), ("S wave in I", "i_s", .1, .05), ("S wave in V6", "v6_s", .1, .05)),
    "irbbb": (_QRS, ("Late upward peak in V1", "v1_late_r", .10, .05), ("S wave in I", "i_s", .1, .05), ("S wave in V6", "v6_s", .1, .05)),
    "avb1": (("PR interval compared with 200 ms", "pr_ms", 200, 8), _P),
    "lafb": (("Turn of the heart axis to the left, compared with -45 degrees", "left_axis", 45, 10), _QRS),
    "imi": (("Number of inferior leads with clear Q waves", "inf_q", 1.5, 1), ("Turn of the heart axis to the left, compared with -30 degrees", "left_axis", 30, 15)),
    "asmi": (("Number of leads V1-V3 with clear Q waves", "as_q", 1.5, 1), _RV, _QRS),
    "ami": (("Number of leads V3-V4 with clear Q waves", "ant_q", .5, 1), _RV, _SOK),
    "lvh": (_SOK, _STN, _TN),
    "isch": (_TN, _STN, _ST, _QRS),
    "std": (_ST, _STN),
}
ZOOM = {  # leads to show, seconds to show, small checks that are each "yes" when the finding is present
    "af": (("II", "V1"), 10, ("Do the distances between the tall spikes change at random?", "Is a small bump missing right before the tall spikes?")),
    "pvc": (("II", "V1", "V5"), 10, ("Is at least one beat clearly wider than the others?", "Does at least one beat with a different shape come early?")),
    "pac": (("II", "V1"), 10, ("Does at least one beat come clearly earlier than expected?", "Does an early beat have the same narrow shape as the other beats?")),
    "brady": (("II",), 10, ("Are most tall spikes more than 5 large squares apart?", "Is there a small bump before every tall spike?")),
    "tachy": (("II",), 10, ("Are most tall spikes less than 3 large squares apart?", "Are the tall spikes evenly spaced?")),
    "sinus_arrhythmia": (("II",), 10, ("Do the distances between the tall spikes get gradually longer and shorter?", "Is there a small bump before every tall spike?")),
    "clbbb": (("I", "V1", "V6"), 4, ("Is the main spike 3 small squares or wider?", "Does the main spike in V1 point down?", "Is the main spike in V6 broad or notched at its top?")),
    "crbbb": (("I", "V1", "V6"), 4, ("Is the main spike 3 small squares or wider?", "Does the main spike in V1 have a second upward peak?", "Does the main spike in V6 end with a broad downward wave?")),
    "irbbb": (("I", "V1", "V2", "V6"), 4, ("Does the main spike in V1 have a second small upward peak?", "Is the main spike narrower than 3 small squares?")),
    "avb1": (("II", "V1"), 4, ("Is the distance from the start of the small bump to the start of the tall spike longer than 5 small squares?",)),
    "lafb": (("I", "II", "III", "aVF"), 4, ("Does the main spike point mostly up in lead I?", "Does the main spike point mostly down in lead II?", "Does the main spike point mostly down in lead aVF?")),
    "imi": (("II", "III", "aVF"), 4, ("Does the main spike in lead aVF start with a clear downward wave?", "Does the main spike in lead II start with a clear downward wave?")),
    "asmi": (("V1", "V2", "V3"), 4, ("Is the upward part of the main spike missing or tiny in V2?", "Is the upward part of the main spike missing or tiny in V3?")),
    "ami": (("V2", "V3", "V4"), 4, ("Is the upward part of the main spike missing or tiny in V3?", "Does the main spike in V4 start with a clear downward wave?")),
    "lvh": (("V1", "V5", "V6"), 4, ("Is the downward spike in V1 very deep?", "Is the upward spike in V5 or V6 very tall?", "Is the T wave upside down in V6?")),
    "isch": (("I", "II", "V4", "V5", "V6"), 4, ("Is the T wave upside down in at least two of these leads?", "Is the line right after the main spike below the baseline in at least two of these leads?")),
    "std": (("II", "V4", "V5", "V6"), 4, ("Is the line right after the main spike below the baseline in at least two of these leads?",)),
}
_PAST = ((.02, "almost never"), (.08, "rarely"), (.18, "in a few"), (.35, "in about a quarter"), (.65, "in about half"), (1.01, "in most"))


def level(value: float | None, limit: float, step: float) -> str:
    """Compare in code; the model only sees where the value lies."""
    if value is None or not math.isfinite(value):
        return "cannot be measured"
    d = (value - limit) / step
    side = "above" if d >= 0 else "below"
    return f"{'just' if abs(d) <= 1 else 'clearly' if abs(d) <= 3 else 'far'} {side} the limit"


def values(features: dict) -> dict:
    v = flat(features)
    minus = lambda k: -v[k] if k in v else None
    return {**v, "st_low": minus("st_min"), "left_axis": minus("axis_deg"), "i_q": minus("i_initial"), "v6_q": minus("v6_initial"),
            "i_s": minus("i_terminal"), "v6_s": minus("v6_terminal")}


def focused_request(features: dict, finding: str, past_share: float | None = None) -> dict:
    v = values(features); name, yes, no = LOOK_FOR[finding]
    lines = [f"{label}: {level(v.get(k), limit, step)}" for label, k, limit, step in FACTS[finding]]
    if past_share is not None:
        lines.append(f"In the most similar past ECGs, cardiologists reported {NAMES[finding]}: {next(w for top, w in _PAST if past_share < top)}")
    return {"model": MODEL, "input": "Findings measured on one ECG:\n" + "\n".join(lines),
            "questions": {finding: {"type": "noul", "instructions": f"Would a cardiologist report {name} on this ECG?",
                                    "criteria": {"true_description": f"The facts fit: {yes}.", "false_description": f"The facts fit better: {no}."}}}}


def zoom_request(png: bytes, finding: str) -> dict:
    leads, _, checks = ZOOM[finding]
    text = f"Part of one ECG. From top to bottom: {', '.join(leads)}. A large square is 5 small squares wide."
    return {"model": MODEL, "input": [{"type": "text", "text": text}, {"type": "image", "data": base64.b64encode(png).decode(),
                                                                       "mime_type": "image/png", "resolution": "high"}],
            "questions": {f"c{j}": {"type": "noul", "instructions": q} for j, q in enumerate(checks)}}


def combine_checks(answers: dict) -> float:
    p = np.clip(list(answers.values()), .005, .995)
    return float(1 / (1 + np.exp(-np.log(p / (1 - p)).mean())))


assert set(FACTS) == set(ZOOM) == set(FINDINGS)
