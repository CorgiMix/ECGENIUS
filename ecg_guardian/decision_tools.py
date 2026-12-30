"""The two Gemini Decision 2 tools of the ECG agent. Each returns one probability per finding.

  windows  reads the sliding-window summary made for Jev: 3 overlapping 5-second windows (rhythm, rate, noise)
           plus whole-record evidence, all in words. Same questions and criteria as Jev.
  picture  looks at the drawn 12-lead ECG and gets no measurements, so it is an independent opinion.

Neither one is told what ECGFounder or the other tool answered. Answers are saved on disk by content, so
asking the same thing again is free and gives the same numbers.
"""
import base64
import hashlib
import io
import json
import os
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from . import conduction_panel as cp, rhythm_panel as rp, structure_panel as sp
from .agent_findings import FINDINGS
from .config import FS_HI, LEADS
from .decision import URL, DecisionError

MODEL = "gemini-decision-2"
PRICE_PER_M = 0.10                 # US dollars per million input tokens; there are no output tokens
CRITERIA = {**rp.CRITERIA, **cp.CRITERIA, **sp.CRITERIA}

# What a reader looks for on the paper, for the picture tool. No measured values: it has to look.
LOOK_FOR = {
    "af": ("atrial fibrillation", "R waves come at random intervals and there are no steady P waves before them", "the rhythm is regular, or steady P waves come before the beats"),
    "pvc": ("ventricular extra beats (PVCs)", "at least one early, wide beat looks clearly different from the others", "all beats look alike"),
    "pac": ("atrial extra beats (PACs)", "at least one beat comes early but looks like the normal beats", "no beat comes early, or the early beats are wide and different"),
    "brady": ("sinus bradycardia", "R waves are more than 5 large squares (1 second) apart, with P waves before them", "R waves are closer than 5 large squares"),
    "tachy": ("sinus tachycardia", "R waves are regular and less than 3 large squares (0.6 second) apart", "R waves are 3 or more large squares apart"),
    "sinus_arrhythmia": ("sinus arrhythmia", "the distance between beats drifts smoothly, with a normal P wave before every beat", "the rhythm is steady, or it is irregular without P waves, or only because of early beats"),
    "clbbb": ("complete left bundle branch block", "the QRS is 3 small squares (0.12 s) or wider, points down in V1, and is broad or notched in I and V6", "the QRS is narrow, or V1 has a late upward peak"),
    "crbbb": ("complete right bundle branch block", "the QRS is 3 small squares (0.12 s) or wider, with a late upward second peak in V1 and a broad S wave in I and V6", "the QRS is narrow, or V1 has no late upward peak"),
    "irbbb": ("incomplete right bundle branch block", "V1 has a small late upward second peak but the QRS is narrower than 3 small squares (0.12 s)", "V1 has no second peak, or the QRS is wide"),
    "avb1": ("first degree AV block", "from the start of the P wave to the start of the QRS is longer than 1 large square (0.2 s) in every beat", "that distance is 1 large square or less"),
    "lafb": ("left anterior fascicular block", "the QRS is mostly up in I and aVL and mostly down in II, III and aVF, and it is not wide", "the QRS is mostly up in II"),
    "imi": ("an old inferior heart attack", "at least two of II, III and aVF start with a clear, wide Q wave", "II, III and aVF have no clear Q waves"),
    "asmi": ("an old anteroseptal heart attack", "R waves are missing or very small in V1 to V3, or these leads show Q waves", "R waves grow normally from V1 to V3"),
    "ami": ("an old anterior heart attack", "V3 and V4 show Q waves, or their R waves are lost", "V3 and V4 have normal R waves"),
    "lvh": ("left ventricular hypertrophy", "S waves in V1 and R waves in V5 or V6 are very tall (together 3.5 mV, 7 large squares, or more)", "the QRS height is normal"),
    "isch": ("ischemic ST-T changes", "several leads show low ST segments or upside-down T waves that a wide QRS does not explain", "ST segments and T waves are normal"),
    "std": ("ST depression", "the ST segment lies below the baseline in at least two leads", "the ST segment is at the baseline or above it"),
}
PICTURE_TEXT = ("A 10-second 12-lead ECG, one lead per row, all at the same time scale. One large square is 0.2 s wide and "
                "0.5 mV high; one small square is 0.04 s wide and 0.1 mV high.")


def _question(text: str, yes: str, no: str) -> dict:
    return {"type": "noul", "instructions": text, "criteria": {"true_description": yes, "false_description": no}}


def windows_request(features: dict) -> dict:
    """features: one ECG from run_panel.compute_features (windows, whole, morph, leads)."""
    state = {**cp.panel_state(features["windows"], features["morph"]), **sp.panel_state(features["windows"], features["leads"]),
             **rp.panel_state(features["windows"], features["whole"])}       # last: keeps the full rhythm windows
    return {"model": MODEL, "input": "Summary of one 10-second 12-lead ECG:\n" + json.dumps(state, indent=1),
            "questions": {k: _question(CRITERIA[k][0], CRITERIA[k][1]["true"], CRITERIA[k][1]["false"]) for k in FINDINGS}}


def picture_request(png: bytes, resolution: str = "high") -> dict:
    return {"model": MODEL,
            "input": [{"type": "text", "text": PICTURE_TEXT},
                      {"type": "image", "data": base64.b64encode(png).decode(), "mime_type": "image/png", "resolution": resolution}],
            "questions": {k: _question(f"Does this ECG show {LOOK_FOR[k][0]}?", *LOOK_FOR[k][1:]) for k in FINDINGS}}


def row_offsets(x: np.ndarray) -> np.ndarray:
    """Height (mV) of each lead's baseline, spaced so that no lead is cut off or drawn over its neighbour."""
    hi, lo = np.maximum(x.max(axis=0), 0.4), np.minimum(x.min(axis=0), -0.4)
    return -np.concatenate([[0.0], np.cumsum(hi[1:] - lo[:-1] + 0.2)])


def draw_ecg(x_hi: np.ndarray, leads=LEADS, seconds: float = 10) -> bytes:
    """(5000, 12) mV -> PNG of the chosen leads, stacked, on standard ECG paper. Fewer seconds = larger."""
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.collections import LineCollection
    from matplotlib.figure import Figure
    x = np.nan_to_num(x_hi) - np.median(np.nan_to_num(x_hi), axis=0)
    x = np.clip(x, -5, 5)[:int(seconds * FS_HI), [list(LEADS).index(k) for k in leads]]     # only electrode faults go beyond 5 mV
    zoom = 10 / seconds
    y0, t = row_offsets(x), np.arange(len(x)) / FS_HI
    top, bottom = x[:, 0].max() + 0.5, y0[-1] + x[:, -1].min() - 0.5
    fig = Figure(figsize=(10.5 * 1.8, (top - bottom) * 0.4 * 1.8 * zoom), dpi=100)     # 0.2 s is as wide as 0.5 mV is high
    ax = fig.add_axes((0, 0, 1, 1)); ax.set_xlim(-0.5 / zoom, seconds); ax.set_ylim(bottom, top); ax.axis("off")
    for step_t, step_v, color, lw in ((0.04, 0.1, "#fbe3e3", 0.4), (0.2, 0.5, "#efb0b0", 0.8)):
        v = [[(a, bottom), (a, top)] for a in np.arange(0, seconds + 1e-6, step_t)]
        h = [[(0, b), (seconds, b)] for b in np.arange(np.ceil(bottom / step_v) * step_v, top, step_v)]
        ax.add_collection(LineCollection(v + h, colors=color, linewidths=lw))
    for j, lead in enumerate(leads):
        ax.plot(t, x[:, j] + y0[j], color="black", lw=1.1)
        ax.text(-0.1 / zoom, y0[j], lead, fontsize=17, va="center", ha="right")
    buf = io.BytesIO()
    FigureCanvasAgg(fig).print_png(buf)
    return buf.getvalue()


class DecisionClient:
    """Sends requests in parallel, waits when Google says "too many", saves answers, and stops at a cost limit."""

    def __init__(self, cache_file: Path, max_cost: float, workers: int = 8):
        self.path, self.max_cost, self.workers = cache_file, max_cost, workers
        self.lock, self.tokens, self.seconds = threading.Lock(), 0, []
        self.saved = {}
        if cache_file.exists():
            self.saved = {r["key"]: r["answers"] for r in map(json.loads, cache_file.read_text(encoding="utf-8").splitlines())}

    @property
    def cost(self) -> float:
        return self.tokens * PRICE_PER_M / 1e6

    def ask(self, body: dict) -> dict:
        key = hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()[:24]
        if key in self.saved:
            return self.saved[key]
        if self.cost >= self.max_cost:
            raise DecisionError(f"stopped at the cost limit of ${self.max_cost:.2f}")
        raw = self._post(body)
        answers = {k: float(raw["answers"][k]["noul"]) for k in body["questions"]}
        if not all(0 <= p <= 1 for p in answers.values()):
            raise DecisionError(f"probability outside 0-1: {answers}")
        with self.lock:
            self.tokens += raw["usage"]["total_input_tokens"]
            self.saved[key] = answers
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("a", encoding="utf-8") as f:
                f.write(json.dumps({"key": key, "model": MODEL, "answers": answers}) + "\n")
        return answers

    def ask_all(self, make_body, items: list) -> list[dict]:
        """make_body(item) runs just before its request, so pictures never pile up in memory."""
        with ThreadPoolExecutor(self.workers) as pool:
            return list(pool.map(lambda item: self.ask(make_body(item)), items))

    def _post(self, body: dict) -> dict:
        key = os.environ.get("GEMINI_API_KEY", "").strip()
        if not key:
            raise DecisionError("GEMINI_API_KEY is empty: put it in the .env file")
        req = urllib.request.Request(URL, data=json.dumps(body).encode(), method="POST",
                                     headers={"Content-Type": "application/json", "x-goog-api-key": key})
        for attempt in range(6):
            start = time.monotonic()
            try:
                with urllib.request.urlopen(req, timeout=60) as r:
                    out = json.loads(r.read())
                self.seconds.append(time.monotonic() - start)
                return out
            except urllib.error.HTTPError as e:
                detail = e.read().decode(errors="replace")[:400]
                if e.code not in (429, 500, 502, 503, 504) or attempt == 5:
                    raise DecisionError(f"Google answered HTTP {e.code}: {detail}") from None
                time.sleep(15 if e.code == 429 else 2 ** attempt)
            except (urllib.error.URLError, TimeoutError) as e:
                if attempt == 5:
                    raise DecisionError(f"no connection to Google: {e}") from None
                time.sleep(2 ** attempt)
        raise DecisionError("unreachable")
