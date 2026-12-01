import pytest

from src.collectors import arxiv


@pytest.fixture(autouse=True)
def clear_arxiv_response_cache():
    """The arXiv collector caches responses in memory; isolate each test."""
    arxiv._ARXIV_CACHE.clear()
    yield
    arxiv._ARXIV_CACHE.clear()
