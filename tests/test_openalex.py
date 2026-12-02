import httpx

from src.collectors.arxiv import ResearchPaper
from src.collectors.openalex import _abstract, _arxiv_id, openalex_work_to_paper
from src.services.research import ResearchService


WORK = {
    "id": "https://openalex.org/W4389519118",
    "doi": "https://doi.org/10.18653/v1/2023.emnlp-main.495",
    "display_name": "Active Retrieval Augmented Generation",
    "publication_date": "2023-05-11",
    "updated_date": "2026-12-01T09:48:08.866793",
    "ids": {"arxiv": "https://arxiv.org/abs/2305.06983v2"},
    "authorships": [
        {"author": {"display_name": "Zhengbao Jiang"}},
        {"author": {"display_name": "Frank F. Xu"}},
    ],
    "abstract_inverted_index": {"Retrieval": [0], "helps": [1], "LLMs": [2]},
    "locations": [{"landing_page_url": "http://arxiv.org/abs/2305.06983"}],
    "topics": [{"display_name": "Topic Modeling"}],
    "keywords": [{"display_name": "retrieval-augmented generation"}],
}


def test_arxiv_id_from_ids_strips_version():
    assert _arxiv_id(WORK) == "2305.06983"


def test_arxiv_id_from_arxiv_doi():
    work = {"doi": "https://doi.org/10.48550/arXiv.1706.03762"}
    assert _arxiv_id(work) == "1706.03762"


def test_arxiv_id_from_location_when_ids_missing():
    work = {"locations": [{"landing_page_url": "https://arxiv.org/abs/2401.15884v3"}]}
    assert _arxiv_id(work) == "2401.15884"


def test_abstract_is_rebuilt_in_word_order():
    assert _abstract(WORK) == "Retrieval helps LLMs"


def test_work_maps_to_arxiv_research_paper():
    paper = openalex_work_to_paper(WORK)

    assert isinstance(paper, ResearchPaper)
    assert paper.id == "2305.06983"
    assert paper.title == "Active Retrieval Augmented Generation"
    assert paper.authors == ["Zhengbao Jiang", "Frank F. Xu"]
    assert str(paper.arxiv_url) == "https://arxiv.org/abs/2305.06983"
    assert str(paper.pdf_url) == "https://arxiv.org/pdf/2305.06983"
    assert paper.categories == ["Topic Modeling", "retrieval-augmented generation"]
    assert paper.source == "arxiv"


def test_work_without_arxiv_id_is_skipped():
    assert openalex_work_to_paper({"display_name": "Journal-only paper"}) is None


def test_research_service_falls_back_to_openalex_when_arxiv_blocked(monkeypatch):
    def blocked(*args, **kwargs):
        request = httpx.Request("GET", "https://export.arxiv.org/api/query")
        raise httpx.HTTPStatusError(
            "403 Forbidden",
            request=request,
            response=httpx.Response(403, request=request),
        )

    monkeypatch.setattr("src.services.research.search_arxiv", blocked)
    monkeypatch.setattr(
        "src.services.research.search_openalex_arxiv",
        lambda **kwargs: [openalex_work_to_paper(WORK)],
    )

    results = ResearchService().search(
        query="retrieval augmented generation",
        sources=["arxiv"],
    )

    assert [item.id for item in results] == ["2305.06983"]
    assert results[0].source == "arxiv"


JOURNAL_WORK = {
    "id": "https://openalex.org/W2000000001",
    "doi": "https://doi.org/10.1038/s41586-021-03819-2",
    "display_name": "Highly accurate protein structure prediction with AlphaFold",
    "publication_date": "2021-07-15",
    "publication_year": 2021,
    "type": "article",
    "cited_by_count": 30000,
    "authorships": [{"author": {"display_name": "John Jumper"}}],
    "abstract_inverted_index": {"Proteins": [0], "are": [1], "essential": [2]},
    "primary_location": {
        "landing_page_url": "https://www.nature.com/articles/s41586-021-03819-2",
        "source": {"display_name": "Nature"},
    },
    "best_oa_location": {
        "pdf_url": "https://www.nature.com/articles/s41586-021-03819-2.pdf",
        "source": {"display_name": "Nature"},
    },
    "open_access": {"is_oa": True, "oa_status": "hybrid"},
    "topics": [{"display_name": "Protein Structure"}],
}


def test_journal_work_maps_to_research_item():
    from src.collectors.openalex import openalex_work_to_item

    item = openalex_work_to_item(JOURNAL_WORK)

    assert item.source == "openalex"
    assert item.id == "W2000000001"
    assert str(item.url) == "https://doi.org/10.1038/s41586-021-03819-2"
    assert item.conference == "Nature"
    assert item.description == "Proteins are essential"
    assert item.metadata["venue"] == "Nature"
    assert item.metadata["year"] == 2021
    assert item.metadata["cited_by_count"] == 30000
    assert item.metadata["is_open_access"] is True
    assert item.metadata["open_access_pdf_url"].endswith(".pdf")
    assert item.metadata["arxiv_id"] is None


def test_arxiv_and_openalex_copies_of_same_paper_are_deduplicated():
    from src.collectors.arxiv import research_paper_to_item
    from src.collectors.openalex import openalex_work_to_item

    arxiv_item = research_paper_to_item(
        openalex_work_to_paper(WORK).model_copy(update={"id": "2305.06983v2"})
    )
    openalex_item = openalex_work_to_item(WORK)

    unique = ResearchService._deduplicate_results([arxiv_item, openalex_item])

    # One result, and it is the richer OpenAlex record (venue, citations),
    # which still carries the arXiv ID.
    assert len(unique) == 1
    assert unique[0].source == "openalex"
    assert unique[0].metadata["arxiv_id"] == "2305.06983"


def test_openalex_source_is_searchable(monkeypatch):
    from src.collectors.openalex import openalex_work_to_item

    monkeypatch.setattr(
        "src.services.research.search_openalex_works",
        lambda **kwargs: [openalex_work_to_item(JOURNAL_WORK)],
    )

    results = ResearchService().search(query="protein structure", sources=["openalex"])

    assert [item.id for item in results] == ["W2000000001"]


def test_most_cited_sort_puts_papers_by_citations_first(monkeypatch):
    from src.collectors.openalex import openalex_work_to_item

    low = openalex_work_to_item({**JOURNAL_WORK, "id": "https://openalex.org/W1",
                                 "doi": "https://doi.org/10.1000/low", "cited_by_count": 10})
    high = openalex_work_to_item({**JOURNAL_WORK, "id": "https://openalex.org/W2",
                                  "doi": "https://doi.org/10.1000/high", "cited_by_count": 5000})
    calls = {}

    def fake_works(**kwargs):
        calls.update(kwargs)
        return [low, high]

    monkeypatch.setattr("src.services.research.search_openalex_works", fake_works)

    results = ResearchService().search(query="protein", sources=["openalex"], sort_by="citations")

    assert [item.id for item in results] == ["W2", "W1"]
    assert calls["sort"] == "cited_by_count:desc"
