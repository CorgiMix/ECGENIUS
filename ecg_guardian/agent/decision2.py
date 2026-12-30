"""Gemini Decision 2 as two tools of the agent. It answers yes/no questions with a probability; it writes no text.

  text   reads our measurements written as words: 3 overlapping 5-s windows (0-5, 2.5-7.5, 5-10 s), the whole
         record, the beat shape and the findings per lead. 17 questions, one per finding, with their criteria.
  photo  reads the picture of the ECG (drawn by scripts/run_gemini_image.py). Those answers already exist for folds 1-9.

Every answer is kept on disk, so an ECG is never paid twice. Nothing sent holds a name, an ECG number or a true answer.
"""

import json
import threading
import time
from pathlib import Path

from .. import conduction_panel as cp, rhythm_panel as rp, structure_panel as sp
from ..config import CACHE_DIR
from .findings import KEYS

MODEL = "gemini-decision-2"
TEXT_VERSION = "text-v1"
TEXT_CACHE = CACHE_DIR / f"{MODEL}_{TEXT_VERSION}_answers.jsonl"
PHOTO_CACHE = CACHE_DIR / f"{MODEL}_paper_answers.jsonl"


def text_state(F: dict) -> dict:
    """What the text reader sees. F: the measurements of one ECG (scripts/run_panel.py compute_features)."""
    return {"segments": F["windows"], "whole_record": F["whole"], "beat_shape": cp.beat_shape(F["morph"]),
            "lead_findings": sp.lead_findings(F["leads"])}


def text_questions() -> dict:
    """The same questions and criteria as the Jev panels, one per finding."""
    q = {k: v for m in (rp, cp, sp) for k, v in m.CRITERIA.items()}
    return {k: {"type": "noul", "instructions": f"{q[k][0]} Yes if: {q[k][1]['true']}. No if: {q[k][1]['false']}."} for k in KEYS}


def read_cache(path: Path) -> dict:
    rows = [json.loads(x) for x in path.read_text().splitlines()] if path.exists() else []
    return {r["ecg_id"]: r["answers"] for r in rows if "answers" in r}


class Decision2:
    """photo(ecg_id) and text(ecg_id, F) -> probability of each of the 17 findings."""

    def __init__(self, client=None, text_cache: Path = TEXT_CACHE, photo_cache: Path = PHOTO_CACHE):
        self.client, self.text_cache, self.lock = client, text_cache, threading.Lock()
        self.texts, self.photos = read_cache(text_cache), read_cache(photo_cache)
        self.tokens = 0                                    # tokens paid in this run

    def photo(self, ecg_id: int) -> dict:
        if ecg_id not in self.photos:
            return {"error": "no picture was read for this ECG"}
        return {k: self.photos[ecg_id][f"dx_{k}"] for k in KEYS}

    def text(self, ecg_id: int, F: dict) -> dict:
        if ecg_id not in self.texts:
            answers = self._ask(text_state(F))
            with self.lock, self.text_cache.open("a") as f:
                f.write(json.dumps({"ecg_id": int(ecg_id), "answers": answers}) + "\n")
            self.texts[ecg_id] = answers
        return self.texts[ecg_id]

    def _ask(self, state: dict) -> dict:
        prompt = [{"type": "text", "text": "Measurements of one 10-second 12-lead ECG, made by code:\n" + json.dumps(state)}]
        for attempt in range(6):
            try:
                r = self.client.decisions.create(model=MODEL, input=prompt, questions=text_questions())
                with self.lock:
                    self.tokens += r.usage.total_input_tokens
                return {k: round(float(r.answers[k].noul), 5) for k in KEYS}
            except Exception as e:                         # rate limit or network: wait and retry; a bad request: stop
                if attempt == 5 or any(c in str(e) for c in ("400", "402", "403")):
                    raise
                time.sleep(2 ** attempt)
