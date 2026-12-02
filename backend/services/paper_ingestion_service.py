from __future__ import annotations

"""
Research paper (OpenAlex) -> workspace ingestion.

Papers from any publisher are ingested into the existing document family so
that downstream retrieval/chat is identical to uploaded documents and arXiv:

1. The paper has an arXiv version -> delegate to the arXiv ingestion path
   (source_type "arxiv"), which downloads the arXiv PDF.
2. Otherwise, if OpenAlex lists an open-access PDF -> download and index it.
3. Otherwise (paywalled, or the publisher blocks the download) -> index the
   title, authors, venue and abstract as a small text document, so the paper
   can still be discussed in chat. ``metadata.full_text`` records which case
   applied.

Download URLs always come from OpenAlex (looked up by work ID on the server),
never from client-supplied metadata.
"""

import ipaddress
import re
import socket
from typing import Any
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
from backend.services.source_service import create_source, list_sources
from backend.services.workspace_document_service import (
    create_workspace_document,
    get_workspace_document,
)
from src.collectors.openalex import (
    _abstract,
    _arxiv_id,
    _open_access_pdf,
    _short_id,
    _venue,
    get_openalex_work,
)
from src.services.document_rag.document_cache import DocumentCache
from src.services.document_rag.document_service import DocumentService


MAX_PDF_BYTES = 50 * 1024 * 1024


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
    with urlopen(request, timeout=45) as response:
        content_length = response.headers.get("Content-Length")
        if content_length and int(content_length) > MAX_PDF_BYTES:
            raise ValueError("The PDF is larger than the 50 MB ingestion limit.")
        data = response.read(MAX_PDF_BYTES + 1)

    if len(data) > MAX_PDF_BYTES:
        raise ValueError("The PDF is larger than the 50 MB ingestion limit.")
    # Publishers often answer bots with an HTML page instead of the PDF.
    if not data.startswith(b"%PDF-"):
        raise ValueError("The publisher did not return a PDF.")
    return data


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
    full_text = False
    download_error = None
    pdf_url = _open_access_pdf(work)

    if pdf_url:
        try:
            raw_bytes = _download_open_access_pdf(pdf_url)
            filename = f"{_slug(paper_title)}.pdf"
            content_type = "application/pdf"
            full_text = True
        except Exception as exc:  # Publisher blocked or not a PDF.
            download_error = f"{type(exc).__name__}: {exc}"

    if not full_text:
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
    _ensure_workspace_document(workspace_id, document_id, document)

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
        "pdf_url": pdf_url if full_text else None,
        "full_text": full_text,
        "full_text_unavailable_reason": (
            None if full_text
            else (download_error or "No open-access PDF is listed for this paper.")
        ),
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
