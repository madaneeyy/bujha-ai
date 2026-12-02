import pytest

from backend.services import metrics_service


@pytest.fixture(autouse=True)
def clean_metrics():
    metrics_service.reset()
    yield
    metrics_service.reset()


def test_empty_snapshot():
    snapshot = metrics_service.snapshot()
    assert snapshot["overall"] == {"requests": 0, "stages": {}}
    assert snapshot["by_scope"] == {}


def test_percentiles_per_stage_and_scope():
    for ms in range(1, 101):  # 1..100 ms
        metrics_service.record_request("document", {"retrieval_ms": ms, "total_ms": ms * 10})
    metrics_service.record_request("github", {"retrieval_ms": 500.0, "total_ms": 900.0})

    snapshot = metrics_service.snapshot()
    document = snapshot["by_scope"]["document"]["stages"]["retrieval_ms"]

    assert document["count"] == 100
    assert document["p50_ms"] == 50.0
    assert document["p95_ms"] == 95.0
    assert document["max_ms"] == 100.0
    assert snapshot["overall"]["requests"] == 101
    assert snapshot["requests_since_start"] == {"document": 100, "github": 1}


def test_missing_and_invalid_timings_are_ignored():
    metrics_service.record_request("general", {"total_ms": 120, "retrieval_ms": None, "llm_wall_ms": -1})

    stages = metrics_service.snapshot()["overall"]["stages"]

    assert set(stages) == {"total_ms"}


def test_window_keeps_only_recent_requests():
    for _ in range(metrics_service.WINDOW + 25):
        metrics_service.record_request("document", {"total_ms": 1.0})

    assert metrics_service.snapshot()["overall"]["requests"] == metrics_service.WINDOW
