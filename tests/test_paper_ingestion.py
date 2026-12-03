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
