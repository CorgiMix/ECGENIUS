"""The 17 findings: names, labels, and where a cardiologist should look for each one."""

import numpy as np

from .. import conduction_panel as cp, rhythm_panel as rp, structure_panel as sp

NAMES = {k: name for m in (rp, cp, sp) for k, (_, name) in m.FINDINGS.items()}
KEYS = list(NAMES)

# finding -> (leads to look at, what to look for)
LOOK_AT = {
    "af": (["II", "V1"], "irregular rhythm without P waves"),
    "pvc": (["II", "V1"], "early, wide beats"),
    "pac": (["II"], "early, narrow beats with a different P wave"),
    "brady": (["II"], "sinus rhythm below 60 per minute"),
    "tachy": (["II"], "sinus rhythm above 100 per minute"),
    "sinus_arrhythmia": (["II"], "normal P waves with a changing rate"),
    "clbbb": (["V1", "V6", "I"], "wide QRS, negative in V1, broad R in I and V6"),
    "crbbb": (["V1", "V6", "I"], "wide QRS with a late R' in V1 and a wide S in I and V6"),
    "irbbb": (["V1", "V2"], "small late R' in V1 with a QRS that is not wide"),
    "avb1": (["II"], "PR interval longer than 200 ms"),
    "lafb": (["I", "II", "aVF"], "left axis: positive in I, negative in II and aVF"),
    "imi": (["II", "III", "aVF"], "pathological Q waves"),
    "asmi": (["V1", "V2", "V3"], "Q waves or lost R waves"),
    "ami": (["V3", "V4"], "Q waves or lost R waves"),
    "lvh": (["V1", "V5", "V6"], "deep S in V1 and tall R in V5 and V6"),
    "isch": (["V4", "V5", "V6"], "ST depression or inverted T waves"),
    "std": (["V4", "V5", "V6"], "ST segment below the baseline"),
}


def labels(scp_codes: dict) -> np.ndarray:
    """PTB-XL answers for the 17 findings: 1, 0, or NaN when the label is uncertain."""
    d = {**rp.labels(scp_codes), **cp.labels(scp_codes), **sp.labels(scp_codes)}
    return np.array([d[k] for k in KEYS], float)


def question(k: str) -> str:
    leads, sign = LOOK_AT[k]
    return f"Do you see {NAMES[k]}? Look at {', '.join(leads)}: {sign}."
