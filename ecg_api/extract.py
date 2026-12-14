"""All API measurements for one record, computed once from its signals with the ecg_guardian library.

Quality decides `reliable`: a value measured in a lead that is noisy in any 2-s window is still
returned, but flagged, so a skill can choose to defer instead of trusting it.
"""

import numpy as np

from ecg_guardian.config import LEADS
from ecg_guardian.features import (
    bad_lead_mask, p_wave_consistency, quality_features, r_peaks, rhythm_window_features,
)
from ecg_guardian.morphology import lead_measures, morphology

from .measurement import measure

NO_MEDIAN_BEAT = "fewer than 3 clean beats to build a median beat"


def _quality(x_hi: np.ndarray, thr: dict, n_beats: int) -> tuple[list[dict], set[str]]:
    bad = bad_lead_mask(quality_features(x_hi), thr).any(axis=0)
    noisy = [LEADS[j] for j in range(12) if bad[j]]
    section = [
        {"name": "beats_detected", "value": n_beats, "unit": "beats", "reference": None, "status": None,
         "lead": None, "reliable": n_beats >= 3},
        {"name": "noisy_leads", "value": noisy, "unit": None, "reference": None, "status": None,
         "lead": None, "reliable": True},
    ]
    return section, set(noisy)


def extract(x_lo: np.ndarray, x_hi: np.ndarray, quality_thr: dict) -> dict[str, list[dict]]:
    """{"quality", "rhythm", "intervals", "morphology"} -> lists of measurement records."""
    peaks = r_peaks(np.asarray(x_lo), x_hi)
    quality, noisy = _quality(x_hi, quality_thr, len(peaks))
    ok = lambda *leads: not noisy.intersection(leads)          # noqa: E731

    whole = rhythm_window_features(peaks, 0, 10)
    rr_var = max(whole["rr_cv"], whole["rr_rmssd_norm"]) if whole["n_beats"] >= 4 else np.nan
    rhythm = [
        measure("heart_rate", whole["hr_bpm"], reason=None if whole["n_beats"] >= 4 else "fewer than 4 beats"),
        measure("rr_variability", rr_var),
        measure("p_wave_consistency", p_wave_consistency(x_hi, peaks), lead="II,V1", reliable=ok("II", "V1")),
    ]

    m = morphology(x_hi, peaks)
    no_beat = NO_MEDIAN_BEAT if np.isnan(m["qrs_ms"]) else None
    intervals = [
        measure("pr_interval", m["pr_ms"], lead="II", reliable=ok("II"),
                reason=no_beat or ("no clear P wave in lead II" if np.isnan(m["pr_ms"]) else None)),
        measure("qrs_duration", m["qrs_ms"], lead="all", reliable=len(noisy) <= 2, reason=no_beat),
    ]

    morph = [
        measure("qrs_axis", m["axis_deg"], lead="I,aVF", reliable=ok("I", "aVF"), reason=no_beat),
        measure("v1_late_r", m["v1_late_r"], lead="V1", reliable=ok("V1"), reason=no_beat),
        measure("v1_terminal", m["v1_terminal"], lead="V1", reliable=ok("V1"), reason=no_beat),
        measure("i_terminal", m["i_terminal"], lead="I", reliable=ok("I"), reason=no_beat),
        measure("v6_terminal", m["v6_terminal"], lead="V6", reliable=ok("V6"), reason=no_beat),
    ]
    per_lead = lead_measures(x_hi, peaks)
    for name, key in [("st_level", "st_mv"), ("t_wave", "t_mv"), ("q_wave", "q_ms"),
                      ("r_amplitude", "r_amp"), ("s_depth", "s_depth")]:
        for j, lead in enumerate(LEADS):
            value = np.nan if per_lead is None else float(per_lead[key][j])
            morph.append(measure(name, value, lead=lead, reliable=ok(lead), reason=no_beat))

    return {"quality": quality, "rhythm": rhythm, "intervals": intervals, "morphology": morph}
