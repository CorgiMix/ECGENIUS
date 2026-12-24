"""The 17 findings and the measurements used by the Hermes agent. One place, so every script agrees.

Cut-offs in the questions are the ones already used in the rhythm, conduction and structure panels
(set on training folds). Labels come from those same panels.
"""
from . import conduction_panel, rhythm_panel, structure_panel

PANELS = (rhythm_panel, conduction_panel, structure_panel)
NAMES = {k: v[1] for p in PANELS for k, v in p.FINDINGS.items()}
FINDINGS = tuple(NAMES)

# key: (plain name sent to Gemini Decision, digits kept)
MEASUREMENTS = {
    "hr_bpm": ("Heart rate (beats per minute)", 0),
    "rr_cv": ("Beat-to-beat variation of rhythm (0 = perfectly regular)", 3),
    "rr_rmssd_norm": ("Change between neighbouring beat intervals (0 = none)", 3),
    "underlying_cv": ("Rhythm variation left after removing early beats", 3),
    "p_cons": ("P wave consistency (1 = same P wave before every beat)", 2),
    "n_early": ("Number of early beats", 0),
    "early_sim": ("Shape similarity of early beats to normal beats (1 = same)", 2),
    "qrs_ms": ("QRS width (ms)", 0),
    "pr_ms": ("PR interval (ms)", 0),
    "axis_deg": ("Heart axis (degrees)", 0),
    "v1_net": ("Net QRS direction in V1 (-1 = all down, 1 = all up)", 2),
    "v1_late_r": ("Late R-prime height in V1 (mV)", 3),
    "i_terminal": ("End of QRS in lead I (mV, negative = S wave)", 3),
    "v6_terminal": ("End of QRS in V6 (mV, negative = S wave)", 3),
    "i_initial": ("Start of QRS in lead I (mV, negative = small q wave)", 3),
    "v6_initial": ("Start of QRS in V6 (mV, negative = small q wave)", 3),
    "inf_q": ("Leads with abnormal Q waves among II, III, aVF", 0),
    "as_q": ("Leads with abnormal Q waves among V1, V2, V3", 0),
    "ant_q": ("Leads with abnormal Q waves among V3, V4", 0),
    "r_v2v3": ("R wave height, V2 plus V3 (mV)", 2),
    "sokolow": ("Sokolow-Lyon voltage, S in V1 plus R in V5 or V6 (mV)", 2),
    "st_mv": ("Lowest ST level, 11 leads without aVR (mV)", 3),
    "st_dep_n": ("Number of leads with ST at -0.05 mV or lower, without aVR", 0),
    "t_inv_n": ("Number of leads with T wave inversion among I, II, aVL, V3-V6", 0),
}

QUESTIONS = {
    "af": "Does this ECG show atrial fibrillation? Yes when the rhythm is irregular (variation 0.12 or more), stays "
          "irregular after removing early beats, and P waves are inconsistent or absent (consistency under 0.4).",
    "pvc": "Does this ECG show ventricular extra beats (PVCs)? Yes when there are early beats whose shape differs "
           "from normal beats (similarity under 0.75).",
    "pac": "Does this ECG show atrial extra beats (PACs)? Yes when there are early beats with the same shape as normal "
           "beats (similarity 0.75 or more) in an otherwise regular rhythm with consistent P waves.",
    "brady": "Does this ECG show sinus bradycardia? Yes when the heart rate is under 60 and P waves are consistent.",
    "tachy": "Does this ECG show sinus tachycardia? Yes when the heart rate is over 100, the rhythm is regular and "
             "P waves are consistent.",
    "sinus_arrhythmia": "Does this ECG show sinus arrhythmia? Yes when the rhythm varies (variation 0.06 or more), "
                        "P waves are consistent, and early beats do not explain the variation.",
    "clbbb": "Does this ECG show complete left bundle branch block? Yes when the QRS is 120 ms or more, V1 points mostly "
             "down, and there are no small q waves in I and V6.",
    "crbbb": "Does this ECG show complete right bundle branch block? Yes when the QRS is 120 ms or more and V1 has a late "
             "R-prime peak (0.10 mV or more) or points mostly up, usually with an S wave at the end of QRS in I and V6.",
    "irbbb": "Does this ECG show incomplete right bundle branch block? Yes when there is a late upward R-prime "
             "peak in lead V1 and the QRS is under 120 ms.",
    "avb1": "Does this ECG show first-degree AV block? Yes when the PR interval is longer than 200 ms.",
    "lafb": "Does this ECG show left anterior fascicular block? Yes when the heart axis is beyond -45 degrees and "
            "there is no left bundle branch block.",
    "imi": "Does this ECG show an old inferior myocardial infarction? Yes when there are abnormal Q waves in at least "
           "2 of the leads II, III, aVF.",
    "asmi": "Does this ECG show an old anteroseptal myocardial infarction? Yes when R waves in V2 plus V3 are small "
            "(under 0.7 mV) or there are abnormal Q waves in at least 2 of V1, V2, V3, and the QRS is under 120 ms.",
    "ami": "Does this ECG show an old anterior myocardial infarction? Yes when there are abnormal Q waves in V3 or V4 "
           "together with small R waves in V2 plus V3 (under 0.7 mV).",
    "lvh": "Does this ECG show left ventricular hypertrophy? Yes when the Sokolow-Lyon voltage is 3.5 mV or more, "
           "especially with ST depression or T wave inversion.",
    "isch": "Does this ECG show ischemic ST-T changes? Yes when several leads have ST depression or T wave inversion "
            "and the QRS is under 120 ms.",
    "std": "Does this ECG show ST depression? Yes when the ST level is clearly below the baseline, "
           "around -0.05 mV or lower.",
}


def label(scp_codes: dict, finding: str) -> float:
    """1 present, 0 absent, NaN uncertain. For sampling and scoring only: never show it to Hermes."""
    for p in PANELS:
        if finding in p.FINDINGS:
            return float(p.labels(scp_codes)[finding])
    raise KeyError(finding)
