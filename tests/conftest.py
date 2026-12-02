import pytest

from src.collectors import arxiv


@pytest.fixture(autouse=True)
def clear_arxiv_response_cache():
    """The arXiv collector caches responses in memory; isolate each test."""
    arxiv._ARXIV_CACHE.clear()
    yield
    arxiv._ARXIV_CACHE.clear()


@pytest.fixture(autouse=True)
def no_live_openalex(monkeypatch):
    """Unit tests must never reach OpenAlex. Its arXiv search is made to
    fail so the (mocked) arXiv API path is exercised as before."""

    def unavailable(**kwargs):
        raise RuntimeError("OpenAlex disabled in unit tests")

    monkeypatch.setattr("src.services.research.search_openalex_arxiv", unavailable)
    monkeypatch.setattr("src.services.research.search_openalex_works", lambda **kwargs: [])
