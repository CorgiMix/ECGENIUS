"""ECG tools plugin for Hermes Agent.

Exposes two tools — ecgfounder and decide — that look up pre-computed
probabilities from a JSON cache file. No model calls happen inside the
Hermes environment; all heavy computation runs in the project .venv via
precompute.py before this plugin is used.

Installation:
    python scripts/install_plugin.py
"""
import os
import json
import sys
from pathlib import Path

# ---------------------------------------------------------------------------
# Cache loading
# ---------------------------------------------------------------------------
# The cache is a list of dicts, one entry per (ecg_id, finding) pair:
# {"ecg_id": int, "finding": str, "ecgfounder_prob": float, "decide_prob": float,
#  and the measurements, each a number or "not measurable"}
#
# We build two lookup structures at import time:
#   _ECGF_CACHE  : {ecg_id: {finding: p}}
#   _DECIDE_CACHE: {(ecg_id, finding): decide_prob}

_ECGF_CACHE: dict = {}
_DECIDE_CACHE: dict = {}


def _load_cache() -> None:
    """Read cache from ECG_CACHE_PATH env var. Called once at import."""
    global _ECGF_CACHE, _DECIDE_CACHE
    cache_path = os.environ.get("ECG_CACHE_PATH", "")
    if not cache_path:
        return
    path = Path(cache_path)
    if not path.exists():
        raise FileNotFoundError(f"ECG_CACHE_PATH={cache_path!r} does not exist")
    with open(path, encoding="utf-8") as f:
        entries = json.load(f)
    for e in entries:
        eid = int(e["ecg_id"])
        finding = str(e["finding"])
        # ecgfounder_prob is per-ECG (same value regardless of finding),
        # but stored per (ecg_id, finding); we keep the last one seen per finding key.
        _ECGF_CACHE.setdefault(eid, {})[finding] = float(e["ecgfounder_prob"])
        _DECIDE_CACHE[(eid, finding)] = float(e["decide_prob"])
    # Every ECG must have the same findings: a missing value is an error, never a silent gap.
    names = {f for probs in _ECGF_CACHE.values() for f in probs}
    for eid, probs in _ECGF_CACHE.items():
        if set(probs) != names:
            raise ValueError(f"ECG {eid}: no values for {sorted(names - set(probs))}")


_load_cache()


def _active_ecg_id() -> int | None:
    """Return the ECG ID for the current session from ECG_SESSION_ID env var."""
    val = os.environ.get("ECG_SESSION_ID", "")
    return int(val) if val else None


# ---------------------------------------------------------------------------
# Tool functions — imported and decorated in __init__.py
# ---------------------------------------------------------------------------

def ecgfounder(ecg_id: int) -> dict:
    """Return pre-computed ECGFounder probabilities for one ECG.

    Args:
        ecg_id: The integer ECG ID to look up.

    Returns a dict: finding name -> probability [0, 1], for every finding.
    """
    # Session guard: only the active ECG is allowed
    active = _active_ecg_id()
    if active is not None and ecg_id != active:
        return {"error": f"ECG {ecg_id} is not the active session ECG ({active}). Call ecgfounder({active})."}

    if ecg_id not in _ECGF_CACHE:
        raise ValueError(f"ECG ID {ecg_id} not found in cache")

    return dict(_ECGF_CACHE[ecg_id])


def decide(ecg_id: int, finding: str) -> float:
    """Return the Gemini Decision probability for one ECG/finding pair.

    Args:
        ecg_id: The integer ECG ID to look up.
        finding: The short finding name, for example "avb1" (the same names ecgfounder returns).

    Returns a float probability in [0, 1].
    """
    # Session guard: only the active ECG is allowed
    active = _active_ecg_id()
    if active is not None and ecg_id != active:
        return f"ECG {ecg_id} is not the active session ECG ({active}). Call decide({active}, ...)."

    key = (ecg_id, finding)
    if key not in _DECIDE_CACHE:
        raise ValueError(f"ECG ID {ecg_id} / finding {finding!r} not found in cache")

    return _DECIDE_CACHE[key]
