"""Gemini Decision: one yes/no probability per finding, from measured numbers.

Uses Google's Decisions API over HTTPS, so no extra package is needed. The key is GEMINI_API_KEY in .env.
Every answer is saved on disk: running again costs nothing and gives the same numbers.
"""
import hashlib
import json
import os
import time
import urllib.error
import urllib.request
from pathlib import Path

from . import config  # noqa: F401  (loads .env)
from .agent_findings import MEASUREMENTS, NAMES, QUESTIONS

URL = "https://generativelanguage.googleapis.com/v1beta/decisions"
MODEL = os.environ.get("DECISION_MODEL", "gemini-decision-2")   # keep the same one for the whole experiment
PROMPT_VERSION = "v2-17findings"
MIN_SECONDS_BETWEEN_REQUESTS = 3.0   # free plan: 50,000 tokens per minute, about 2,000 per request
_last_request = 0.0


class DecisionError(RuntimeError):
    pass


def build_body(measurements: dict, ecgfounder: dict | None) -> dict:
    """ecgfounder=None means it is not available yet: it is left out, never sent as a made-up 0.5."""
    facts = {name: measurements[k] for k, (name, _) in MEASUREMENTS.items()}
    if ecgfounder is not None:
        facts["Probabilities from ECGFounder, an ECG model"] = {n: ecgfounder[k] for k, n in NAMES.items()}
    return {"model": MODEL, "input": "Measurements of one 10-second 12-lead ECG:\n" + json.dumps(facts, indent=1),
            "questions": {k: {"type": "noul", "instructions": q} for k, q in QUESTIONS.items()}}


def _post(body: dict) -> dict:
    global _last_request
    key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not key:
        raise DecisionError("GEMINI_API_KEY is empty. Paste your key into the .env file and save it.")
    req = urllib.request.Request(URL, data=json.dumps(body).encode(), method="POST",
                                 headers={"Content-Type": "application/json", "x-goog-api-key": key})
    for attempt in range(6):
        time.sleep(max(0.0, _last_request + MIN_SECONDS_BETWEEN_REQUESTS - time.monotonic()))
        _last_request = time.monotonic()
        wait = 2 ** attempt
        try:
            with urllib.request.urlopen(req, timeout=60) as r:
                return json.loads(r.read())
        except urllib.error.HTTPError as e:
            detail = e.read().decode(errors="replace")[:500]
            if e.code not in (429, 500, 502, 503, 504) or attempt == 5:
                raise DecisionError(f"Google answered HTTP {e.code}: {detail}") from None
            if e.code == 429:                # too many requests: wait for the next minute
                wait = 60
        except (urllib.error.URLError, TimeoutError) as e:
            if attempt == 5:
                raise DecisionError(f"No connection to Google: {e}") from None
        time.sleep(wait)
    raise DecisionError("unreachable")


def ask(measurements: dict, ecgfounder: dict | None, cache_file: Path) -> dict:
    """{finding: probability} for all 17 findings of one ECG, in one request."""
    body = build_body(measurements, ecgfounder)
    key = hashlib.sha256((PROMPT_VERSION + json.dumps(body, sort_keys=True)).encode()).hexdigest()[:20]
    if cache_file.exists():
        for line in cache_file.read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            if row["key"] == key:
                return row["answers"]
    raw = _post(body)
    try:
        answers = {k: float(raw["answers"][k]["noul"]) for k in QUESTIONS}
    except (KeyError, TypeError, ValueError):
        raise DecisionError(f"Unexpected answer from Google: {json.dumps(raw)[:600]}") from None
    if not all(0 <= p <= 1 for p in answers.values()):
        raise DecisionError(f"Probability outside 0-1: {answers}")
    cache_file.parent.mkdir(parents=True, exist_ok=True)
    with cache_file.open("a", encoding="utf-8") as f:
        f.write(json.dumps({"key": key, "model": MODEL, "answers": answers}) + "\n")
    return answers
