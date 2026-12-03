from __future__ import annotations

"""
Research paper (OpenAlex) -> workspace ingestion.

Papers from any publisher are ingested into the existing document family so
that downstream retrieval/chat is identical to uploaded documents and arXiv:

1. The paper has an arXiv version -> delegate to the arXiv ingestion path
   (source_type "arxiv"), which downloads the arXiv PDF.
2. Otherwise, look for a free full text (``paper_full_text``): every
   open-access PDF OpenAlex lists, then PubMed Central, then an arXiv
   preprint with the same title and author.
3. Otherwise (closed, or every host blocks or times out) -> index the
   title, authors, venue and abstract as a small text document, so the paper
   can still be discussed in chat. ``metadata.full_text`` records which case
   applied, ``full_text_origin`` where the text came from, and
   ``full_text_unavailable_reason`` why there is none, in plain words.
   ``retry_paper_full_text`` looks again later, and ``attach_uploaded_pdf``
   takes a PDF the user supplies.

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
from backend.services.paper_full_text import (
    FullText,
    fetch_full_text,
    unavailable_reason,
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




MIN_UPLOADED_PDF_CHARS = 2000
MAX_UPLOADED_PDF_BYTES = 50 * 1024 * 1024


def _store_document(
    raw_bytes: bytes,
    filename: str,
    content_type: str,
    min_characters: int = 0,
) -> tuple[str, dict[str, Any]]:
    document = DocumentCache.get_or_extract(
        filename=filename,
        raw_bytes=raw_bytes,
        content_type=content_type,
        extractor=DocumentService.extract,
    )
    if int(document.get("characters") or 0) < min_characters:
        raise ValueError(
            "No readable text was found in this PDF (it may be a scan). "
            "The abstract is still indexed."
        )
    return _persist_document(
        document=document,
        raw_bytes=raw_bytes,
        content_type=content_type,
    )


def _full_text_metadata(found: FullText | None, failures: list[str]) -> dict[str, Any]:
    return {
        "full_text": found is not None,
        "full_text_origin": found.origin if found else None,
        "pdf_url": found.url if found else None,
        "full_text_unavailable_reason": None if found else unavailable_reason(failures),
        "full_text_checked_at": _now(),
    }


def _index_paper(work: dict[str, Any], paper_title: str) -> dict[str, Any]:
    """Store the paper's free full text if one is found, otherwise its abstract."""
    found, failures = fetch_full_text(work)

    if found:
        document_id, document = _store_document(
            found.raw_bytes, f"{_slug(paper_title)}{found.extension}", found.content_type
        )
    else:
        document_id, document = _store_document(
            _abstract_document_text(work, paper_title).encode("utf-8"),
            f"{_slug(paper_title)}_abstract.txt",
            "text/plain",
        )
    return {
        "document_id": document_id,
        "document": document,
        "metadata": _full_text_metadata(found, failures),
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
        **indexed["metadata"],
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


def _abstract_only_paper(workspace_id: str, source_id: str) -> dict[str, Any]:
    source = get_source(source_id)
    if source is None or str(source.get("workspace_id")) != str(workspace_id):
        raise LookupError("Source not found in this workspace.")
    if str(source.get("source_type") or "").strip().lower() != "paper":
        raise ValueError("Only research papers added from search have an abstract-only version.")
    return source


def _save_metadata(source: dict[str, Any], metadata: dict[str, Any]) -> dict[str, Any]:
    response = (
        supabase.table("workspace_sources")
        .update({"metadata": metadata})
        .eq("id", source["id"])
        .execute()
    )
    return response.data[0] if response.data else {**source, "metadata": metadata}


def _swap_in_full_text(
    workspace_id: str,
    source: dict[str, Any],
    document_id: str,
    document: dict[str, Any],
    full_text_metadata: dict[str, Any],
) -> dict[str, Any]:
    """Point the source at its new full-text document and drop the abstract one."""
    _ensure_workspace_document(workspace_id, document_id, document)
    metadata = dict(source.get("metadata") or {})
    old_document_id = str(metadata.get("document_id") or "")
    if old_document_id and old_document_id != document_id:
        delete_workspace_document(document_id=old_document_id, workspace_id=workspace_id)
    metadata.update({**full_text_metadata, "document_id": document_id})
    return _save_metadata(source, metadata)


def retry_paper_full_text(workspace_id: str, source_id: str) -> dict[str, Any]:
    """
    Look again for a free full text of an abstract-only paper source.

    On success the source points at the new full-text document and the
    abstract document's workspace association is removed. On failure only the
    reason and check time are updated; the abstract stays indexed.
    """
    source = _abstract_only_paper(workspace_id, source_id)
    metadata = dict(source.get("metadata") or {})
    if metadata.get("full_text", True):
        return source  # Already full text.

    openalex_id = _short_id(str(metadata.get("openalex_id") or ""))
    if not openalex_id:
        raise ValueError("This paper has no OpenAlex work ID to retry with.")

    work = get_openalex_work(openalex_id)
    paper_title = str(source.get("title") or work.get("display_name") or "").strip() or f"Paper {openalex_id}"
    found, failures = fetch_full_text(work)

    if found is None:
        metadata.update(_full_text_metadata(None, failures))
        return _save_metadata(source, metadata)

    document_id, document = _store_document(
        found.raw_bytes, f"{_slug(paper_title)}{found.extension}", found.content_type
    )
    return _swap_in_full_text(workspace_id, source, document_id, document, _full_text_metadata(found, []))


def attach_uploaded_pdf(
    workspace_id: str,
    source_id: str,
    raw_bytes: bytes,
) -> dict[str, Any]:
    """
    Replace an abstract-only paper's text with a PDF the user supplies
    (e.g. downloaded through their library). The paper keeps its title,
    DOI and citation.
    """
    source = _abstract_only_paper(workspace_id, source_id)
    if len(raw_bytes) > MAX_UPLOADED_PDF_BYTES:
        raise ValueError("The PDF is larger than the 50 MB limit.")
    if not raw_bytes.startswith(b"%PDF-"):
        raise ValueError("That file is not a PDF.")

    paper_title = str(source.get("title") or "paper")
    document_id, document = _store_document(
        raw_bytes,
        f"{_slug(paper_title)}.pdf",
        "application/pdf",
        min_characters=MIN_UPLOADED_PDF_CHARS,
    )

    return _swap_in_full_text(
        workspace_id,
        source,
        document_id,
        document,
        {
            "full_text": True,
            "full_text_origin": "uploaded PDF",
            "pdf_url": None,
            "full_text_unavailable_reason": None,
            "full_text_checked_at": _now(),
        },
    )
