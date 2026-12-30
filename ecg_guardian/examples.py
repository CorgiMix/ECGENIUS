"""Example pictures for one finding: what it looks like, and what looks similar but is something else.

Only training patients (folds 1-7) with a clean recording. Chosen by code, never by hand: a model trained on the other training
patients scores everyone; we take 2 clear and 2 mild ECGs with the finding, and 4 without it that have a condition known to look similar
(2 that look more alike than most, 2 ordinary ones; not the very hardest ones, because those are often simply mislabelled). The patient is drawn in exactly the same style, so like is compared with like.
"""
import io
import json
import pickle

import numpy as np
import pandas as pd

from .agent_findings import FINDINGS, NAMES, label
from .config import CACHE_DIR, FS_HI, LEADS, RESULTS_DIR
from .features import r_peaks
from .labels import load_metadata
from .morphology import _SOS_ST, PRE, median_beat, qrs_bounds
from .signals import load_hi

RHYTHM = {"af", "pvc", "pac", "brady", "tachy", "sinus_arrhythmia"}
SHOW = {"clbbb": "I aVL V1 V2 V5 V6", "crbbb": "I V1 V2 V5 V6", "irbbb": "I V1 V2 V5 V6", "avb1": "I II V1 V2 V5", "lafb": "I aVL II III aVF", "imi": "I aVL II III aVF", "asmi": "V1 V2 V3 V4 V5", "ami": "V1 V2 V3 V4 V5",
        "lvh": "I aVL V1 V2 V3 V5 V6", "isch": "I aVL II III aVF V2 V3 V4 V5 V6", "std": "I aVL II III aVF V2 V3 V4 V5 V6"}
SIMILAR = {"af": ["SARRH", "PAC", "SVARR", "AFLT"], "pvc": ["PAC", "SARRH", "CLBBB"], "pac": ["PVC", "SARRH", "AFIB"], "brady": ["SR"], "tachy": ["AFIB", "SVTAC", "SR"], "sinus_arrhythmia": ["PAC", "AFIB", "SR"],
           "clbbb": ["IVCD", "ILBBB", "LVH"], "crbbb": ["IRBBB", "IVCD"], "irbbb": ["CRBBB", "NORM"], "avb1": ["NORM"], "lafb": ["IMI", "LVH"], "imi": ["LAFB", "NORM"], "asmi": ["LVH", "LAFB", "NORM"], "ami": ["LVH", "LAFB", "NORM"],
           "lvh": ["NORM", "LAFB"], "isch": ["CLBBB", "CRBBB", "LVH", "DIG"], "std": ["NDT", "LVH", "STACH"]}
NOT_WITH = {"std": ("ISC", "INJ", "NST"), "isch": ("STD", "NST", "INJ", "INVT"), "imi": ("QWAVE",), "asmi": ("QWAVE", "AMI", "ALMI"), "ami": ("QWAVE", "ASMI", "ALMI"), "lvh": ("VCLVH", "HVOLT")}   # a "no" example must not carry a closely related label
WORDS = {"SARRH": "sinus arrhythmia", "PAC": "atrial extra beats", "SVARR": "another atrial arrhythmia", "AFLT": "atrial flutter", "CLBBB": "left bundle branch block", "PVC": "ventricular extra beats", "AFIB": "atrial fibrillation", "SVTAC": "supraventricular tachycardia",
         "SR": "sinus rhythm", "IVCD": "unspecific conduction delay", "ILBBB": "incomplete left bundle branch block", "LVH": "left ventricular hypertrophy", "IRBBB": "incomplete right bundle branch block", "CRBBB": "complete right bundle branch block",
         "NORM": "normal ECG", "IMI": "inferior infarction", "LAFB": "left anterior fascicular block", "DIG": "digitalis effect", "NDT": "unspecific T wave changes", "STACH": "sinus tachycardia"}


def choose(folder=RESULTS_DIR / "examples") -> dict:
    """{finding: [{ecg_id, has, text}]}: 4 with, 4 without. Saved, so every run shows the same examples."""
    path = folder / "chosen.json"
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    import sys
    from .config import PROJECT_DIR
    sys.path.insert(0, str(PROJECT_DIR / "scripts"))
    from run_boosting import to_row
    from xgboost import XGBClassifier
    db = load_metadata(); feats = {}
    for f in range(1, 8):
        feats.update(pickle.loads((CACHE_DIR / f"features_agent1_fold{f}.pkl").read_bytes()))
    t = db[(db.strat_fold < 8) & db.validated_by_human & db[["baseline_drift", "static_noise", "burst_noise", "electrodes_problems"]].isna().all(axis=1) & ~db.scp_codes.map(lambda c: "PACE" in c)]
    t = t[[i in feats and feats[i]["leads"] is not None and feats[i]["morph"] is not None for i in t.index]]
    X, part, out = pd.DataFrame([to_row(feats[i]) for i in t.index], index=t.index), t.strat_fold.values % 3, {}
    for f in FINDINGS:
        y = np.array([label(c, f) for c in t.scp_codes]); p = np.full(len(y), np.nan)
        for k in range(3):                                                                  # folds share no patients
            tr, te = (part != k) & ~np.isnan(y), part == k
            p[te] = XGBClassifier(n_estimators=120, learning_rate=.08, max_depth=4, random_state=0, n_jobs=4).fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
        used, rows = set(), []

        def take(mask, q, text):
            idx = np.flatnonzero(mask & ~t.patient_id.isin(used).values)
            if len(idx):
                i = idx[np.argsort(p[idx], kind="stable")][min(int(q * len(idx)), len(idx) - 1)]; used.add(t.patient_id.iloc[i]); c = t.scp_codes.iloc[i]
                rows.append({"ecg_id": int(t.index[i]), "has": bool(y[i]), "text": text(c)})
        for q, w in ((.85, "clear"), (.75, "clear"), (.35, "mild"), (.25, "mild")):
            take(y == 1, q, lambda c, w=w: f"YES, {w}")
        sure_no = (y == 0) & (p < .3) & ~t.scp_codes.map(lambda c: any(k.startswith(NOT_WITH.get(f, ('?',))) for k in c)).values
        like = [t.scp_codes.map(lambda c, s=s: s in c).values & sure_no for s in SIMILAR[f]]; n = len(like)
        for j, q in enumerate((.8, .8, .5, .5)):
            s = SIMILAR[f][j % n]; take(like[j % n], q, lambda c, s=s: f"NO: {WORDS[s]}")
        out[f] = rows
    folder.mkdir(parents=True, exist_ok=True); path.write_text(json.dumps(out, indent=1), encoding="utf-8"); return out


def _grid(ax, x0, x1, y0, y1):
    from matplotlib.collections import LineCollection
    for st, sv, col, lw in ((.04, .1, "#fbe3e3", .4), (.2, .5, "#efb0b0", .8)):
        v = [[(a, y0), (a, y1)] for a in np.arange(np.ceil(x0 / st) * st, x1 + 1e-6, st)]; h = [[(x0, b), (x1, b)] for b in np.arange(np.ceil(y0 / sv) * sv, y1 + 1e-6, sv)]
        ax.add_collection(LineCollection(v + h, colors=col, linewidths=lw))


def sheet(rows: list[tuple[str, np.ndarray]], finding: str) -> bytes:
    """rows: (title, signal (5000, 12)). Rhythm findings: 10 s of II and V1. Others: the average beat of the leads that matter."""
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    IN, parts = 1.55, []                                                                    # inches per 0.5 mV = per 0.2 s, divided by 2 below
    for title, x in rows:
        x = np.nan_to_num(x).astype(float)
        if finding in RHYTHM:
            x = x - np.median(x, axis=0); parts.append((title, [(n, np.arange(len(x)) / FS_HI, np.clip(x[:, LEADS.index(n)], -2, 2.5)) for n in ("II", "V1")]))
        else:
            med = median_beat(x, r_peaks(x.reshape(-1, 5, 12).mean(axis=1), x), sos=_SOS_ST); on, _ = qrs_bounds(med); med = med - np.median(med[:, max(on - 20, 0):max(on - 4, 1)], axis=1)[:, None]
            a, b = int((PRE - .32) * FS_HI), int((PRE + .44) * FS_HI); parts.append((title, [(n, np.arange(b - a) / FS_HI, np.clip(med[LEADS.index(n), a:b], -3.5, 3.5)) for n in SHOW[finding].split()]))
    lanes = []                                                                              # one lane: list of (lead, t, y) side by side
    for title, leads in parts:
        lanes += [(title if j == 0 else "", [l]) for j, l in enumerate(leads)] if finding in RHYTHM else [(title, leads)]
    scale = IN / 2 if finding not in RHYTHM else .36; gap = .12; width = max(sum(l[1][-1] + gap for l in ls) for _, ls in lanes)
    spans = [(min(min(l[2].min() for l in ls), -.4) - .15, max(max(l[2].max() for l in ls), .4) + .15) for _, ls in lanes]; W = (width / .2) * scale + .2; heads = [.34 if t else .04 for t, _ in lanes]
    H = sum((hi - lo) / .5 * scale + h for (lo, hi), h in zip(spans, heads)) + .1; fig = Figure(figsize=(W, H), dpi=80); top = H
    for (title, ls), (lo, hi), h in zip(lanes, spans, heads):
        if title:
            fig.text(.1 / W, (top - .24) / H, title, fontsize=13, weight="bold", color="black")
        top -= h; hh = (hi - lo) / .5 * scale; left = .1
        for name, t, y in ls:
            w = t[-1] / .2 * scale; ax = fig.add_axes((left / W, (top - hh) / H, w / W, hh / H)); ax.set_xlim(0, t[-1]); ax.set_ylim(lo, hi); ax.axis("off"); _grid(ax, 0, t[-1], lo, hi)
            ax.plot(t, y, color="black", lw=1.5 if finding not in RHYTHM else 1.0); ax.text(.02, hi - .06, name, fontsize=11, va="top", color="#1f3fa8", weight="bold"); left += w + gap / .2 * scale
        top -= hh
    buf = io.BytesIO(); FigureCanvasAgg(fig).print_png(buf); return buf.getvalue()


def example_pictures(finding: str, folder=RESULTS_DIR / "examples") -> list[tuple[str, bytes]]:
    """[(caption, png)], one picture per example so that nothing gets lost when a model shrinks it."""
    rows = choose(folder)[finding]; paths = [folder / finding / f"{k + 1}.png" for k in range(len(rows))]; names = [f"Example {k + 1}. {NAMES[finding]}: {r['text']}" for k, r in enumerate(rows)]
    if not all(p.exists() for p in paths):
        db = load_metadata(); (folder / finding).mkdir(exist_ok=True)
        for p, n, x in zip(paths, names, load_hi(db.loc[[r["ecg_id"] for r in rows]])):
            p.write_bytes(sheet([(n, x)], finding))
    return [(n, p.read_bytes()) for n, p in zip(names, paths)]
