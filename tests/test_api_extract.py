"""Measurements extracted from a signal, checked on synthetic ECGs with known values."""

import numpy as np
import pytest

from ecg_api.extract import extract
from synthetic_ecg import QUALITY_THR, synthetic_ecg


def _get(section: list[dict], name: str) -> dict:
    return next(m for m in section if m["name"] == name)


@pytest.mark.parametrize("pr_ms, status", [(160, "normal"), (260, "above")])
def test_pr_interval_matches_the_true_value(pr_ms, status):
    pr = _get(extract(*synthetic_ecg(pr_ms=pr_ms), QUALITY_THR)["intervals"], "pr_interval")
    assert abs(pr["value"] - pr_ms) <= 30
    assert pr["status"] == status
    assert pr["lead"] == "II"


def test_heart_rate_matches_the_true_rate():
    hr = _get(extract(*synthetic_ecg(hr_bpm=75), QUALITY_THR)["rhythm"], "heart_rate")
    assert abs(hr["value"] - 75) <= 2
    assert hr["status"] == "normal"


def test_every_section_is_present():
    out = extract(*synthetic_ecg(), QUALITY_THR)
    assert set(out) == {"quality", "rhythm", "intervals", "morphology"}


def test_flat_line_gives_null_measurements_not_an_error():
    flat_lo, flat_hi = np.zeros((1000, 12), np.float32), np.zeros((5000, 12), np.float32)
    out = extract(flat_lo, flat_hi, QUALITY_THR)
    pr = _get(out["intervals"], "pr_interval")
    assert pr["value"] is None
    assert pr["reliable"] is False
    assert pr["reason"]
