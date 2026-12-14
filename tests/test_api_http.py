"""HTTP behaviour of the ECG Tools API, on synthetic records (no PTB-XL needed)."""

import pytest
from fastapi.testclient import TestClient

from ecg_api.app import create_app
from synthetic_ecg import QUALITY_THR, synthetic_ecg


class FakeSource:
    """Record 1 in training fold 1 (PR 260 ms), record 2 in the test fold 10."""
    quality_thr = QUALITY_THR
    folds = {1: 1, 2: 10}

    def __init__(self):
        self.loads = 0

    def fold(self, ecg_id: int) -> int | None:
        return self.folds.get(ecg_id)

    def signals(self, ecg_id: int):
        self.loads += 1
        return synthetic_ecg(pr_ms=260)


@pytest.fixture
def source():
    return FakeSource()


@pytest.fixture
def client(source):
    return TestClient(create_app(source))


@pytest.mark.parametrize("section", ["quality", "rhythm", "intervals", "morphology"])
def test_each_section_returns_measurements(client, section):
    r = client.get(f"/ecg/1/{section}")
    assert r.status_code == 200
    body = r.json()
    assert body["ecg_id"] == 1
    assert body["measurements"]


def test_intervals_report_the_long_pr(client):
    ms = client.get("/ecg/1/intervals").json()["measurements"]
    pr = next(m for m in ms if m["name"] == "pr_interval")
    assert pr["status"] == "above"
    assert pr["reference"]["upper"] == 200


def test_unknown_record_is_404(client):
    assert client.get("/ecg/999/intervals").status_code == 404


def test_test_fold_is_locked_by_default(client):
    r = client.get("/ecg/2/intervals")
    assert r.status_code == 403


def test_test_fold_opens_when_allowed(source):
    client = TestClient(create_app(source, allowed_folds=set(range(1, 11))))
    assert client.get("/ecg/2/intervals").status_code == 200


def test_signals_are_processed_once_per_record(client, source):
    for section in ["quality", "rhythm", "intervals", "morphology"]:
        client.get(f"/ecg/1/{section}")
    assert source.loads == 1
