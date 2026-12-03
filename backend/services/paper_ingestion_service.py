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

import re
from datetime import datetime, timezone
from typing import Any

from backend.db.database import supabase
from backend.services.arxiv_ingestion_service import (
    _persist_document,
    ingest_arxiv_source,
    normalize_arxiv_id,
)
from backend.services.open_access_pdf import (
    _download_first_available_pdf,
    _open_access_pdfs,
    _unavailable_reason,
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
