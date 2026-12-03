import pytest

from backend.services import llm_service


@pytest.fixture(autouse=True)
def clean_limits():
    llm_service._rate_limits.clear()
    yield
    llm_service._rate_limits.clear()


def test_groq_reset_durations_are_parsed():
    assert llm_service._parse_duration("6h15m50.4s") == pytest.approx(6 * 3600 + 15 * 60 + 50.4)
    assert llm_service._parse_duration("2m59.56s") == pytest.approx(179.56)
    assert llm_service._parse_duration("547ms") == pytest.approx(0.547)
    assert llm_service._parse_duration("") is None
    assert llm_service._parse_duration("soon") is None


def test_rate_limit_headers_are_recorded():
    assert llm_service.get_rate_limits() is None  # nothing before the first call

    llm_service.record_rate_limits({
        "x-ratelimit-limit-requests": "1000",
        "x-ratelimit-remaining-requests": "739",
        "x-ratelimit-reset-requests": "6h15m50.4s",
        "x-ratelimit-limit-tokens": "8000",
        "x-ratelimit-remaining-tokens": "7927",
        "x-ratelimit-reset-tokens": "547ms",
    })

    limits = llm_service.get_rate_limits()
    assert limits["requests_per_day"] == 1000
    assert limits["requests_remaining"] == 739
    assert limits["tokens_per_minute"] == 8000
    assert limits["tokens_remaining"] == 7927
    assert limits["requests_reset_at"] - limits["observed_at"] == pytest.approx(22550.4)


def test_responses_without_rate_limit_headers_are_ignored():
    llm_service.record_rate_limits({"content-type": "application/json"})
    assert llm_service.get_rate_limits() is None
