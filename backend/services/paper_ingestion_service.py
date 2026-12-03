from __future__ import annotations

"""
Research paper (OpenAlex) -> workspace ingestion.

Papers from any publisher are ingested into the existing document family so
that downstream retrieval/chat is identical to uploaded documents and arXiv:

1. The paper has an arXiv version -> delegate to the arXiv ingestion path
   (source_type "arxiv"), which downloads the arXiv PDF.
2. Otherwise, try every open-access PDF OpenAlex lists (best location first),
   retrying once when a host does not respond.
3. Otherwise (paywalled, or every host blocks or times out) -> index the
   title, authors, venue and abstract as a small text document, so the paper
   can still be discussed in chat. ``metadata.full_text`` records which case
   applied and ``full_text_unavailable_reason`` says why, in plain words.
   ``retry_paper_full_text`` tries the download again later.

Download URLs always come from OpenAlex (looked up by work ID on the server),
never from client-supplied metadata.
"""

import ipaddress
import re
import socket
import time
from datetime import datetime, timezone
from typing import Any, Callable
from urllib.error import HTTPError, URLError
from urllib.parse import urlparse
from urllib.request import Request, urlopen

from backend.db.database import supabase
from backend.services.arxiv_ingestion_service import (
    _persist_document,
    ingest_arxiv_source,
    normalize_arxiv_id,
)
from backend.services.document_chunk_service import get_document_chunks
from backend.services.document_storage_service import get_document
from backend.services.source_service import create_source, get_source, list_sources
from backend.services.workspace_document_service import (
    create_workspace_document,
    delete_workspace_document,
    get_workspace_document,
)
from src.collectors.openalex import (
    _abstract,
    _arxiv_id,
    _short_id,
    _venue,
    get_openalex_work,
)
from src.services.document_rag.document_cache import DocumentCache
from src.services.document_rag.document_service import DocumentService


MAX_PDF_BYTES = 50 * 1024 * 1024
DOWNLOAD_TIMEOUT_SECONDS = 45
RETRY_PAUSE_SECONDS = 2


class NotAPdfError(ValueError):
    """The host answered, but not with a PDF (often an HTML bot check)."""


def _is_public_http_url(url: str) -> bool:
    """Only download from public http(s) hosts (defence against SSRF)."""
    parsed = urlparse(url)
    if parsed.scheme not in {"http", "https"} or not parsed.hostname:
        return False
    try:
        for info in socket.getaddrinfo(parsed.hostname, None):
            address = ipaddress.ip_address(info[4][0])
            if (
                address.is_private
                or address.is_loopback
                or address.is_link_local
                or address.is_reserved
                or address.is_multicast
            ):
                return False
    except (socket.gaierror, ValueError):
        return False
    return True


def _download_open_access_pdf(pdf_url: str) -> bytes:
    if not _is_public_http_url(pdf_url):
        raise ValueError("The open-access PDF URL is not a public web address.")

    request = Request(
        pdf_url,
        headers={
            "User-Agent": "SmartResearchDashboard/0.1 (research project; open-access PDF ingestion)",
            "Accept": "application/pdf",
        },
    )
    with urlopen(request, timeout=DOWNLOAD_TIMEOUT_SECONDS) as response:
        content_length = response.headers.get("Content-Length")
        if content_length and int(content_length) > MAX_PDF_BYTES:
            raise ValueError("The PDF is larger than the 50 MB ingestion limit.")
        data = response.read(MAX_PDF_BYTES + 1)

    if len(data) > MAX_PDF_BYTES:
        raise ValueError("The PDF is larger than the 50 MB ingestion limit.")
    # Publishers often answer bots with an HTML page instead of the PDF.
    if not data.startswith(b"%PDF-"):
        raise NotAPdfError("The publisher did not return a PDF.")
    return data


def _open_access_pdfs(work: dict[str, Any]) -> list[str]:
    """Every directly downloadable open-access PDF URL, best location first."""
    candidates = [(work.get("best_oa_location") or {}).get("pdf_url")]
    for location in work.get("locations") or []:
        if isinstance(location, dict) and location.get("is_oa"):
            candidates.append(location.get("pdf_url"))

    urls: list[str] = []
    for url in candidates:
        url = str(url or "").strip()
        if url and url not in urls:
            urls.append(url)
    return urls


def _is_transient(exc: Exception) -> bool:
    """Timeouts and connection failures are worth one more try; refusals are not."""
    if isinstance(exc, HTTPError):
        return exc.code >= 500 or exc.code == 429
    return isinstance(exc, (URLError, TimeoutError, ConnectionError, socket.timeout))


def _describe_failure(url: str, exc: Exception) -> str:
    host = urlparse(url).hostname or url
    if isinstance(exc, HTTPError):
        if exc.code in {401, 403}:
            return f"{host} refused automated downloads (HTTP {exc.code})"
        if exc.code == 404:
            return f"{host} answered \"not found\" (HTTP 404)"
        return f"{host} returned an error (HTTP {exc.code})"
    if isinstance(exc, NotAPdfError):
        return f"{host} returned a web page instead of the PDF"
    if _is_transient(exc):
        return f"{host} did not respond"
    return f"{host}: {exc}"


def _download_first_available_pdf(
    urls: list[str],
    download: Callable[[str], bytes] = _download_open_access_pdf,
    pause: Callable[[float], None] = time.sleep,
) -> tuple[bytes | None, str | None, list[str]]:
    """
    Try each URL in order; retry a URL once when the host did not respond.

    Returns (pdf bytes, the URL that worked, one plain-language failure per
    URL that did not).
    """
    failures: list[str] = []
    for url in urls:
        for attempt in (1, 2):
            try:
                return download(url), url, failures
            except Exception as exc:
                if attempt == 1 and _is_transient(exc):
                    pause(RETRY_PAUSE_SECONDS)
                    continue
                failures.append(_describe_failure(url, exc))
                break
    return None, None, failures


def _unavailable_reason(urls: list[str], failures: list[str]) -> str:
    if not urls:
        return "No open-access PDF is listed for this paper."
    return "The full text could not be downloaded: " + "; ".join(failures) + "."


def _index_paper(work: dict[str, Any], paper_title: str) -> dict[str, Any]:
    """Download the open-access PDF (or fall back to the abstract) and store it."""
    urls = _open_access_pdfs(work)
    raw_bytes, pdf_url, failures = _download_first_available_pdf(urls)
    full_text = raw_bytes is not None

    if full_text:
        filename = f"{_slug(paper_title)}.pdf"
        content_type = "application/pdf"
    else:
        raw_bytes = _abstract_document_text(work, paper_title).encode("utf-8")
        filename = f"{_slug(paper_title)}_abstract.txt"
        content_type = "text/plain"

    document = DocumentCache.get_or_extract(
        filename=filename,
        raw_bytes=raw_bytes,
        content_type=content_type,
        extractor=DocumentService.extract,
    )
    document_id, document = _persist_document(
        document=document,
        raw_bytes=raw_bytes,
        content_type=content_type,
    )
    return {
        "document_id": document_id,
        "document": document,
        "full_text": full_text,
        "pdf_url": pdf_url,
        "reason": None if full_text else _unavailable_reason(urls, failures),
    }


def _slug(text: str, limit: int = 60) -> str:
    slug = re.sub(r"[^A-Za-z0-9]+", "_", text).strip("_")
    return (slug[:limit] or "paper").rstrip("_")


def _abstract_document_text(work: dict[str, Any], title: str) -> str:
    authors = ", ".join(
        str((a.get("author") or {}).get("display_name") or "").strip()
        for a in (work.get("authorships") or [])[:20]
        if isinstance(a, dict)
    )
    lines = [f"# {title}", ""]
    if authors:
        lines.append(f"Authors: {authors}")
    venue = _venue(work)
    if venue:
        lines.append(f"Published in: {venue}")
    if work.get("publication_year"):
        lines.append(f"Year: {work['publication_year']}")
    if work.get("doi"):
        lines.append(f"DOI: {work['doi']}")
    lines += [
        "",
        "Note: the full text of this paper is not openly available, so only "
        "its abstract and bibliographic details are indexed.",
        "",
        "# Abstract",
        "",
        _abstract(work) or "No abstract is available for this paper.",
    ]
    return "\n".join(lines)


def _find_workspace_paper_source(workspace_id: str, openalex_id: str) -> dict[str, Any] | None:
    for source in list_sources(workspace_id) or []:
        if str(source.get("source_type") or "").strip().lower() != "paper":
            continue
        metadata = source.get("metadata") or {}
        if isinstance(metadata, dict) and str(metadata.get("openalex_id") or "") == openalex_id:
            return source
    return None


def _ensure_workspace_document(workspace_id: str, document_id: str, document: dict[str, Any]) -> None:
    if get_workspace_document(document_id=document_id, workspace_id=workspace_id):
        return
    create_workspace_document(
        workspace_id=workspace_id,
        document_id=document_id,
        filename=str(document.get("filename") or f"{document_id}"),
        content_type=document.get("content_type") or "application/octet-stream",
        pages=document.get("pages"),
        characters=document.get("characters"),
        size_bytes=document.get("size_bytes"),
        status="ready",
    )


def ingest_paper_source(
    workspace_id: str,
    title: str,
    url: str | None = None,
    metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Add one OpenAlex paper to a workspace as a document-backed source."""
    incoming = dict(metadata or {})
    openalex_id = _short_id(
        str(incoming.get("openalex_id") or incoming.get("research_id") or "")
    )
    if not openalex_id:
        raise ValueError("An OpenAlex work ID is required to add this paper.")

    work = get_openalex_work(openalex_id)
    openalex_id = _short_id(work.get("id") or openalex_id)
    paper_title = str(work.get("display_name") or title or "").strip() or f"Paper {openalex_id}"

    # 1. Papers with an arXiv version use the arXiv pipeline.
    arxiv_id = _arxiv_id(work)
    if arxiv_id:
        try:
            normalize_arxiv_id(arxiv_id)
            return ingest_arxiv_source(
                workspace_id=workspace_id,
                title=paper_title,
                url=f"https://arxiv.org/abs/{arxiv_id}",
                metadata={**incoming, "arxiv_id": arxiv_id, "openalex_id": openalex_id},
            )
        except ValueError:
            pass  # Unusual identifier: fall through to the generic path.

    # Idempotent: the paper is already in this workspace.
    existing = _find_workspace_paper_source(workspace_id, openalex_id)
    if existing:
        document_id = str((existing.get("metadata") or {}).get("document_id") or "")
        document = get_document(document_id) if document_id else None
        if document and get_document_chunks(document_id):
            _ensure_workspace_document(workspace_id, document_id, document)
            return existing

    # 2. Open-access full text, 3. otherwise the abstract.
    indexed = _index_paper(work, paper_title)
    document_id = indexed["document_id"]
    full_text = indexed["full_text"]
    _ensure_workspace_document(workspace_id, document_id, indexed["document"])

    doi = str(work.get("doi") or "").strip() or None
    landing = str(((work.get("primary_location") or {}).get("landing_page_url")) or "").strip() or None
    canonical_url = doi or landing or f"https://openalex.org/{openalex_id}"

    final_metadata: dict[str, Any] = {
        **incoming,
        "provider": "openalex",
        "openalex_id": openalex_id,
        "doi": doi,
        "venue": _venue(work),
        "year": work.get("publication_year"),
        "cited_by_count": int(work.get("cited_by_count") or 0),
        "document_id": document_id,
        "canonical_url": canonical_url,
        "pdf_url": indexed["pdf_url"],
        "full_text": full_text,
        "full_text_unavailable_reason": indexed["reason"],
        "full_text_checked_at": _now(),
        "title": paper_title,
        "ingestion_status": "ready",
        "source_family": "document",
    }

    existing = _find_workspace_paper_source(workspace_id, openalex_id)
    if existing:
        response = (
            supabase.table("workspace_sources")
            .update({"title": paper_title, "url": canonical_url, "metadata": final_metadata})
            .eq("id", existing["id"])
            .execute()
        )
        return response.data[0] if response.data else existing

    return create_source(
        workspace_id=workspace_id,
        source_type="paper",
        title=paper_title,
        url=canonical_url,
        metadata=final_metadata,
    )


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def retry_paper_full_text(workspace_id: str, source_id: str) -> dict[str, Any]:
    """
    Try again to download the full text of an abstract-only paper source.

    On success the source points at the new full-text document and the
    abstract document's workspace association is removed. On failure only the
    reason and check time are updated; the abstract stays indexed.
    """
    source = get_source(source_id)
    if source is None or str(source.get("workspace_id")) != str(workspace_id):
        raise LookupError("Source not found in this workspace.")
    if str(source.get("source_type") or "").strip().lower() != "paper":
        raise ValueError("Only research papers added from search can be retried.")

    metadata = dict(source.get("metadata") or {})
    if metadata.get("full_text", True):
        return source  # Already full text.

    openalex_id = _short_id(str(metadata.get("openalex_id") or ""))
    if not openalex_id:
        raise ValueError("This paper has no OpenAlex work ID to retry with.")

    work = get_openalex_work(openalex_id)
    paper_title = str(source.get("title") or work.get("display_name") or "").strip() or f"Paper {openalex_id}"
    urls = _open_access_pdfs(work)
    raw_bytes, pdf_url, failures = _download_first_available_pdf(urls)

    if raw_bytes is None:
        metadata.update({
            "full_text_unavailable_reason": _unavailable_reason(urls, failures),
            "full_text_checked_at": _now(),
        })
    else:
        content_type = "application/pdf"
        document = DocumentCache.get_or_extract(
            filename=f"{_slug(paper_title)}.pdf",
            raw_bytes=raw_bytes,
            content_type=content_type,
            extractor=DocumentService.extract,
        )
        document_id, document = _persist_document(
            document=document,
            raw_bytes=raw_bytes,
            content_type=content_type,
        )
        _ensure_workspace_document(workspace_id, document_id, document)

        old_document_id = str(metadata.get("document_id") or "")
        if old_document_id and old_document_id != document_id:
            delete_workspace_document(document_id=old_document_id, workspace_id=workspace_id)

        metadata.update({
            "document_id": document_id,
            "pdf_url": pdf_url,
            "full_text": True,
            "full_text_unavailable_reason": None,
            "full_text_checked_at": _now(),
        })

    response = (
        supabase.table("workspace_sources")
        .update({"metadata": metadata})
        .eq("id", source_id)
        .execute()
    )
    return response.data[0] if response.data else {**source, "metadata": metadata}
