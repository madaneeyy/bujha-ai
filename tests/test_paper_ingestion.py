"""Open-access PDF selection, retry and failure reasons for OpenAlex papers."""

from urllib.error import HTTPError, URLError

from backend.services.open_access_pdf import (
    NotAPdfError,
    _describe_failure,
    _download_first_available_pdf,
    _open_access_pdfs,
    _unavailable_reason,
)


def _no_pause(_seconds: float) -> None:
    pass


def test_open_access_pdfs_lists_every_free_copy_best_first_without_duplicates():
    work = {
        "best_oa_location": {"pdf_url": "https://repo.example/a.pdf"},
        "locations": [
            {"is_oa": True, "pdf_url": None},
            {"is_oa": True, "pdf_url": "https://repo.example/a.pdf"},
            {"is_oa": False, "pdf_url": "https://paywall.example/b.pdf"},
            {"is_oa": True, "pdf_url": "https://mirror.example/c.pdf"},
        ],
    }
    assert _open_access_pdfs(work) == [
        "https://repo.example/a.pdf",
        "https://mirror.example/c.pdf",
    ]


def test_open_access_pdfs_empty_when_nothing_is_listed():
    assert _open_access_pdfs({"best_oa_location": None, "locations": []}) == []


def test_timeout_is_retried_once_then_succeeds():
    calls = []

    def download(url):
        calls.append(url)
        if len(calls) == 1:
            raise URLError("timed out")
        return b"%PDF-1.7"

    data, url, failures = _download_first_available_pdf(
        ["https://slow.example/p.pdf"], download, _no_pause
    )
    assert data == b"%PDF-1.7"
    assert url == "https://slow.example/p.pdf"
    assert failures == []
    assert len(calls) == 2


def test_refusal_is_not_retried_and_the_next_copy_is_tried():
    calls = []

    def download(url):
        calls.append(url)
        if "publisher" in url:
            raise HTTPError(url, 403, "Forbidden", {}, None)
        return b"%PDF-1.7"

    data, url, failures = _download_first_available_pdf(
        ["https://publisher.example/p.pdf", "https://repo.example/p.pdf"],
        download,
        _no_pause,
    )
    assert url == "https://repo.example/p.pdf"
    assert calls == ["https://publisher.example/p.pdf", "https://repo.example/p.pdf"]
    assert failures == ["publisher.example refused automated downloads (HTTP 403)"]


def test_all_copies_failing_reports_each_reason():
    def download(url):
        if "slow" in url:
            raise URLError("timed out")
        raise NotAPdfError("The publisher did not return a PDF.")

    data, url, failures = _download_first_available_pdf(
        ["https://slow.example/p.pdf", "https://html.example/p.pdf"],
        download,
        _no_pause,
    )
    assert data is None and url is None
    assert failures == [
        "slow.example did not respond",
        "html.example returned a web page instead of the PDF",
    ]
    assert _unavailable_reason(["a", "b"], failures) == (
        "The full text could not be downloaded: slow.example did not respond; "
        "html.example returned a web page instead of the PDF."
    )


def test_reason_when_no_copy_is_listed():
    assert _unavailable_reason([], []) == "No open-access PDF is listed for this paper."


def test_server_errors_count_as_transient():
    error = HTTPError("https://x.example/p.pdf", 503, "Unavailable", {}, None)
    assert _describe_failure("https://x.example/p.pdf", error) == (
        "x.example returned an error (HTTP 503)"
    )


PROMPT_CHECK = """
from backend.main import format_retrieved_context, build_system_prompt

chunk = {
    "source_type": "paper",
    "document_id": "d1",
    "paper_title": "Some Paper",
    "paper_full_text": False,
    "content": "We present a benchmark.",
}
context = format_retrieved_context([chunk])
assert "ABSTRACT ONLY" in context, context
prompt = build_system_prompt(context, {}, "summarize the paper")
assert 'When a source is marked "ABSTRACT ONLY"' in prompt
print("ok")
"""


def test_abstract_only_sources_get_an_explicit_prompt_rule():
    # Run in a separate interpreter: importing backend.main applies the
    # deployed GitHub retrieval settings to shared classes, which would leak
    # into other tests in this process. Placeholder Supabase settings let it
    # import where there is no .env (CI); only prompt formatting runs.
    import os
    import subprocess
    import sys
    from pathlib import Path

    env = {
        **os.environ,
        "SUPABASE_URL": os.environ.get("SUPABASE_URL") or "http://localhost:54321",
        "SUPABASE_SECRET_KEY": os.environ.get("SUPABASE_SECRET_KEY") or "test-key",
    }
    result = subprocess.run(
        [sys.executable, "-c", PROMPT_CHECK],
        cwd=Path(__file__).resolve().parents[1],
        env=env,
        capture_output=True,
        text=True,
        timeout=300,
    )
    assert result.returncode == 0, result.stderr[-2000:]
    assert result.stdout.strip().endswith("ok")


def test_not_found_wording_does_not_claim_the_pdf_is_gone():
    error = HTTPError("https://repo.example/p.pdf", 404, "Not Found", {}, None)
    assert _describe_failure("https://repo.example/p.pdf", error) == (
        'repo.example answered "not found" (HTTP 404)'
    )


# ------------------------------------------------------------------
# Further full-text sources: PubMed Central and arXiv preprints
# ------------------------------------------------------------------

from types import SimpleNamespace

from backend.services.paper_full_text import (
    fetch_full_text,
    find_arxiv_preprint,
    jats_to_text,
    pmc_id,
    unavailable_reason,
)

JATS = b"""<article><front><article-meta>
<title-group><article-title>Kidney Editing</article-title></title-group>
<abstract><p>We review CRISPR in the kidney.</p></abstract>
</article-meta></front><body>
<sec><title>Introduction</title><p>CRISPR is a tool.</p>
<sec><title>History</title><p>It began in bacteria.</p></sec></sec>
<sec><title>Methods</title><p>We searched PubMed.</p></sec>
</body></article>"""

WORK = {
    "display_name": "A Survey of Reinforcement Learning from Human Feedback",
    "authorships": [{"author": {"display_name": "Timo Kaufmann"}}],
    "best_oa_location": None,
    "locations": [],
    "ids": {},
}


def test_pmc_id_from_ids_or_landing_page():
    assert pmc_id({"ids": {"pmcid": "https://www.ncbi.nlm.nih.gov/pmc/articles/230816"}}) == "PMC230816"
    assert pmc_id({"locations": [{"landing_page_url": "https://pmc.ncbi.nlm.nih.gov/articles/PMC7032036/"}]}) == "PMC7032036"
    assert pmc_id({"ids": {}, "locations": []}) is None


def test_jats_keeps_headings_and_paragraphs():
    text = jats_to_text(JATS)
    assert text.startswith("# Kidney Editing")
    assert "## Abstract\n\nWe review CRISPR in the kidney." in text
    assert "## Introduction\n\nCRISPR is a tool." in text
    assert "### History\n\nIt began in bacteria." in text
    assert "## Methods" in text


def test_jats_without_body_is_not_full_text():
    assert jats_to_text(b"<article><front/></article>") is None


def _arxiv_hit(title, authors, arxiv_id="2312.14925v2"):
    return SimpleNamespace(title=title, authors=authors, id=f"http://arxiv.org/abs/{arxiv_id}")


def test_arxiv_preprint_needs_exact_title_and_a_shared_author():
    hit = _arxiv_hit("A Survey of Reinforcement Learning from Human Feedback", ["Timo Kaufmann", "Paul Weng"])
    assert find_arxiv_preprint(WORK, lambda q: [hit]) == "2312.14925"

    other_authors = _arxiv_hit(WORK["display_name"], ["Someone Else"])
    assert find_arxiv_preprint(WORK, lambda q: [other_authors]) is None

    other_title = _arxiv_hit("A Survey of Reinforcement Learning", ["Timo Kaufmann"])
    assert find_arxiv_preprint(WORK, lambda q: [other_title]) is None


def test_short_titles_are_not_searched_on_arxiv():
    def search(query):
        raise AssertionError("should not search")

    work = {**WORK, "display_name": "Protein structure prediction"}
    assert find_arxiv_preprint(work, search) is None


def _no_pdf(url):
    raise HTTPError(url, 403, "Forbidden", {}, None)


def test_full_text_falls_back_to_pubmed_central():
    work = {
        **WORK,
        "best_oa_location": {"pdf_url": "https://publisher.example/p.pdf"},
        "ids": {"pmcid": "PMC123"},
    }
    long_jats = JATS.replace(b"We searched PubMed.", b"We searched PubMed. " * 400)
    found, failures = fetch_full_text(
        work,
        download_pdf=_no_pdf,
        fetch_xml=lambda url: long_jats,
        search_arxiv=lambda q: [],
        pause=lambda s: None,
    )
    assert found.origin == "PubMed Central"
    assert found.content_type == "text/plain"
    assert "europepmc" in found.url
    assert failures == ["publisher.example refused automated downloads (HTTP 403)"]


def test_full_text_falls_back_to_arxiv_preprint():
    hit = _arxiv_hit(WORK["display_name"], ["Timo Kaufmann"])
    found, failures = fetch_full_text(
        WORK,
        download_pdf=lambda url: b"%PDF-1.7",
        fetch_xml=lambda url: b"",
        search_arxiv=lambda q: [hit],
        pause=lambda s: None,
    )
    assert found.origin == "arXiv preprint 2312.14925"
    assert found.url == "https://arxiv.org/pdf/2312.14925"
    assert failures == []


def test_no_free_copy_reason():
    found, failures = fetch_full_text(
        {**WORK, "display_name": "Fundamentals"},
        download_pdf=_no_pdf,
        fetch_xml=lambda url: b"",
        search_arxiv=lambda q: [],
    )
    assert found is None and failures == []
    assert unavailable_reason(failures).startswith("No free copy of the full text was found")
