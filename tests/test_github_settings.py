import pytest

from backend.services import github_settings


class FakeService:
    PATH_RANKING = "lexical"
    PREFER_PRIMARY_FILES = False
    QUERY_EXPANSION = False
    query_expander = None


def expander(**kwargs):
    return ["x.py"]


@pytest.fixture(autouse=True)
def clean_env(monkeypatch):
    for name in ("GITHUB_PATH_RANKING", "GITHUB_PREFER_PRIMARY_FILES", "GITHUB_QUERY_EXPANSION",
                 "GITHUB_RELEVANCE_FILTER"):
        monkeypatch.delenv(name, raising=False)


def test_defaults_are_the_benchmarked_best_configuration():
    settings = github_settings.configure_github_retrieval(FakeService, expander)

    assert settings == {"path_ranking": "fused", "prefer_primary_files": True,
                        "query_expansion": True, "relevance_filter": False}
    assert FakeService.query_expander(question="q") == ["x.py"]


def test_everything_can_be_switched_back_from_the_environment(monkeypatch):
    monkeypatch.setenv("GITHUB_PATH_RANKING", "lexical")
    monkeypatch.setenv("GITHUB_PREFER_PRIMARY_FILES", "false")
    monkeypatch.setenv("GITHUB_QUERY_EXPANSION", "0")
    monkeypatch.setenv("GITHUB_RELEVANCE_FILTER", "true")

    settings = github_settings.configure_github_retrieval(FakeService, expander)

    assert settings == {"path_ranking": "lexical", "prefer_primary_files": False,
                        "query_expansion": False, "relevance_filter": True}


def test_invalid_path_ranking_is_rejected(monkeypatch):
    monkeypatch.setenv("GITHUB_PATH_RANKING", "magic")
    with pytest.raises(ValueError):
        github_settings.configure_github_retrieval(FakeService, expander)


def test_expansion_uses_a_short_timeout(monkeypatch):
    from backend.services import github_query_expansion as gqe

    seen = {}

    def fake_chat(*, messages, stream=False, timeout=None):
        seen["timeout"] = timeout
        raise TimeoutError("slow LLM")

    monkeypatch.setattr(gqe.llm_service, "chat", fake_chat)
    terms = gqe.expand_query(question="Where?", repository="o/r", description="", layout=["src/"])

    assert terms == []  # falls back to no expansion
    assert seen["timeout"] == gqe.TIMEOUT_SECONDS <= 10
