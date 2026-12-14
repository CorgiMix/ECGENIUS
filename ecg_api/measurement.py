"""One measurement as the API returns it: exact value, unit, guideline limits with their source, status.

Guideline limits are fixed here and never learned. Decision logic (borderline margins, measurement-bias
offsets, when to defer) belongs to the skills, which the learning loop may edit; this file it may not.
"""

import math

# name -> (unit, decimals, reference or None). Limits are exclusive: "above" means value > upper.
SPECS: dict[str, tuple[str, int, dict | None]] = {
    "pr_interval": ("ms", 0, {
        "lower": 120, "upper": 200,
        "source": "ACC/AHA/HRS 2018 bradycardia guideline: 1st-degree AV block = PR > 200 ms"}),
    "qrs_duration": ("ms", 0, {
        "lower": None, "upper": 110,
        "source": "AHA/ACCF/HRS 2009 (Surawicz): incomplete RBBB QRS 110-119 ms, complete >= 120 ms"}),
    "heart_rate": ("bpm", 0, {
        "lower": 60, "upper": 100,
        "source": "AHA/ACCF/HRS ECG standardization: normal sinus rate 60-100 bpm"}),
    "st_level": ("mV", 2, {
        "lower": -0.05, "upper": None,
        "source": "Fourth Universal Definition of MI 2018: ST depression >= 0.05 mV in 2 contiguous leads"}),
    "qrs_axis": ("deg", 0, {
        "lower": -30, "upper": 90,
        "source": "AHA/ACCF/HRS 2009 (Surawicz): normal adult QRS axis -30 to +90 deg"}),
    "rr_variability": ("ratio", 3, None),
    "p_wave_consistency": ("ratio", 2, None),
    "v1_late_r": ("mV", 2, None),
    "v1_terminal": ("mV", 2, None),
    "i_terminal": ("mV", 2, None),
    "v6_terminal": ("mV", 2, None),
    "t_wave": ("mV", 2, None),
    "q_wave": ("ms", 0, None),
    "r_amplitude": ("mV", 2, None),
    "s_depth": ("mV", 2, None),
}


def _status(value: float, ref: dict | None) -> str | None:
    if ref is None:
        return None
    if ref["lower"] is not None and value < ref["lower"]:
        return "below"
    if ref["upper"] is not None and value > ref["upper"]:
        return "above"
    return "normal"


def measure(name: str, value: float | None, lead: str | None = None, reliable: bool = True,
            reason: str | None = None) -> dict:
    """The API's measurement record. A missing or NaN value comes back as null, unreliable, with a reason."""
    unit, decimals, ref = SPECS[name]
    out = {"name": name, "value": None, "unit": unit, "reference": ref, "status": None, "lead": lead,
           "reliable": False}
    if value is None or not math.isfinite(value):
        return out | {"reason": reason or "could not be measured"}
    v = float(value)
    out |= {"value": int(round(v)) if decimals == 0 else round(v, decimals), "status": _status(v, ref),
            "reliable": reliable}
    return out | {"reason": reason} if reason else out
