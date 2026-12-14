"""The measurement contract every ECG Tools API endpoint returns. Run with: uv run pytest"""

import math

from ecg_api.measurement import measure


def test_value_above_the_guideline_limit_is_marked_above():
    m = measure("pr_interval", 236.4, lead="II")
    assert m["value"] == 236
    assert m["unit"] == "ms"
    assert m["status"] == "above"
    assert m["reference"]["upper"] == 200
    assert m["reference"]["source"]          # every limit cites a guideline
    assert m["lead"] == "II"
    assert m["reliable"] is True


def test_value_inside_the_limits_is_marked_normal():
    assert measure("pr_interval", 160)["status"] == "normal"


def test_value_below_the_lower_limit_is_marked_below():
    assert measure("pr_interval", 100)["status"] == "below"


def test_failed_measurement_returns_null_with_a_reason():
    m = measure("pr_interval", math.nan, reason="no clear P wave in lead II")
    assert m["value"] is None
    assert m["status"] is None
    assert m["reliable"] is False
    assert m["reason"] == "no clear P wave in lead II"


def test_measurement_without_a_guideline_limit_has_no_status():
    m = measure("rr_variability", 0.08)
    assert m["reference"] is None
    assert m["status"] is None
    assert m["value"] == 0.08
