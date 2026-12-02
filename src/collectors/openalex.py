"""
arXiv paper search through OpenAlex.

Used as a fallback when the arXiv API (export.arxiv.org) refuses requests.
arXiv rate-limits and blocks by IP address, and shared cloud hosts such as
Render are frequently answered with HTTP 403/429. OpenAlex indexes arXiv, so
the same papers can be found there and returned in the arXiv
``ResearchPaper`` shape; adding a paper to a workspace still downloads the
PDF from arxiv.org.

OpenAlex requires a free API key for a useful daily budget
(https://openalex.org/settings/api). Set ``OPENALEX_API_KEY``; without it the
requests share a very small per-IP allowance.
"""

from __future__ import annotations

import os
import re
from datetime import datetime, timezone
from typing import Any

from src.clients.http import get
from src.collectors.arxiv import ResearchPaper

import json


OPENALEX_WORKS_URL = "https://api.openalex.org/works"

# OpenAlex source id of the arXiv repository.
OPENALEX_ARXIV_SOURCE_ID = "S4306400194"

_ARXIV_ID_RE = re.compile(
    r"arxiv\.org/(?:abs|pdf)/([^\s?#]+?)(?:v\d+)?(?:\.pdf)?/?$",
    re.IGNORECASE,
)
_ARXIV_DOI_RE = re.compile(r"10\.48550/arxiv\.(.+)$", re.IGNORECASE)


def _arxiv_id(work: dict[str, Any]) -> str | None:
    """Extract the arXiv identifier (without version) from an OpenAlex work."""
    ids = work.get("ids") or {}
    candidates = [ids.get("arxiv"), work.get("doi")]
    candidates += [
        location.get("landing_page_url")
        for location in work.get("locations") or []
        if isinstance(location, dict)
    ]

    for value in candidates:
        if not value:
            continue
        text = str(value).strip()
        match = _ARXIV_ID_RE.search(text) or _ARXIV_DOI_RE.search(text)
        if match:
            return match.group(1)

    return None


def _abstract(work: dict[str, Any]) -> str:
    """Rebuild the abstract from OpenAlex's inverted index."""
    index = work.get("abstract_inverted_index") or {}
    if not isinstance(index, dict) or not index:
        return ""

    positions: dict[int, str] = {}
    for word, offsets in index.items():
        for offset in offsets or []:
            positions[int(offset)] = word

    return " ".join(positions[i] for i in sorted(positions))


def _date(value: Any) -> datetime:
    text = str(value or "").strip()
    for fmt in ("%Y-%m-%dT%H:%M:%S.%f", "%Y-%m-%dT%H:%M:%S", "%Y-%m-%d"):
        try:
            return datetime.strptime(text, fmt).replace(tzinfo=timezone.utc)
        except ValueError:
            continue
    return datetime(1970, 1, 1, tzinfo=timezone.utc)


def openalex_work_to_paper(work: dict[str, Any]) -> ResearchPaper | None:
    """Convert one OpenAlex work into an arXiv ResearchPaper, if it is on arXiv."""
    arxiv_id = _arxiv_id(work)
    title = str(work.get("display_name") or work.get("title") or "").strip()
    if not arxiv_id or not title:
        return None

    authors = [
        str((authorship.get("author") or {}).get("display_name") or "").strip()
        for authorship in work.get("authorships") or []
        if isinstance(authorship, dict)
    ]

    # OpenAlex has no arXiv categories; topics/keywords are the closest tags.
    tags: list[str] = []
    for key in ("topics", "keywords"):
        for entry in work.get(key) or []:
            name = str((entry or {}).get("display_name") or "").strip()
            if name and name not in tags:
                tags.append(name)

    published = _date(work.get("publication_date"))
    updated = _date(work.get("updated_date")) if work.get("updated_date") else published

    return ResearchPaper(
        id=arxiv_id,
        title=title,
        authors=[name for name in authors if name],
        abstract=_abstract(work),
        published=published,
        updated=updated,
        categories=tags[:8],
        primary_category=tags[0] if tags else "",
        pdf_url=f"https://arxiv.org/pdf/{arxiv_id}",
        arxiv_url=f"https://arxiv.org/abs/{arxiv_id}",
    )


_WORK_FIELDS = (
    "id,doi,ids,display_name,title,publication_date,publication_year,"
    "updated_date,type,cited_by_count,authorships,abstract_inverted_index,"
    "locations,primary_location,best_oa_location,open_access,topics,keywords"
)


def _fetch_works(params: dict[str, Any]) -> list[dict[str, Any]]:
    """Call the OpenAlex works endpoint (adds the API key when configured)."""
    params = dict(params)
    api_key = os.getenv("OPENALEX_API_KEY", "").strip()
    if api_key:
        params["api_key"] = api_key

    text = get(
        OPENALEX_WORKS_URL,
        params=params,
        headers={"User-Agent": "SmartResearchDashboard/0.1 (research project)"},
        timeout=20.0,
        retries=1,
        backoff=2.0,
    )
    return json.loads(text).get("results") or []


def search_openalex_arxiv(
    query: str,
    max_results: int = 20,
) -> list[ResearchPaper]:
    """Search arXiv papers through OpenAlex."""
    if not query.strip():
        raise ValueError("query must not be empty")

    works = _fetch_works({
        "search": query,
        "filter": f"locations.source.id:{OPENALEX_ARXIV_SOURCE_ID}",
        "per-page": max(1, min(int(max_results), 50)),
        "select": _WORK_FIELDS,
    })

    papers: list[ResearchPaper] = []
    seen: set[str] = set()
    for work in works:
        paper = openalex_work_to_paper(work)
        if paper is None or paper.id in seen:
            continue
        seen.add(paper.id)
        papers.append(paper)

    return papers


# ---------------------------------------------------------------------
# All scholarly works (every publisher, venue and field)
# ---------------------------------------------------------------------

def _short_id(openalex_id: str) -> str:
    return str(openalex_id or "").rstrip("/").rsplit("/", 1)[-1]


def _venue(work: dict[str, Any]) -> str | None:
    for key in ("primary_location", "best_oa_location"):
        source = ((work.get(key) or {}).get("source") or {})
        name = str(source.get("display_name") or "").strip()
        if name:
            return name
    return None


def _open_access_pdf(work: dict[str, Any]) -> str | None:
    """A directly downloadable open-access PDF URL, if OpenAlex knows one."""
    best = work.get("best_oa_location") or {}
    if best.get("pdf_url"):
        return str(best["pdf_url"])
    for location in work.get("locations") or []:
        if isinstance(location, dict) and location.get("is_oa") and location.get("pdf_url"):
            return str(location["pdf_url"])
    return None


def openalex_work_to_item(work: dict[str, Any]):
    """Convert an OpenAlex work into the common ResearchItem model."""
    from src.models.research import ResearchItem

    openalex_id = _short_id(work.get("id") or "")
    title = str(work.get("display_name") or work.get("title") or "").strip()
    if not openalex_id or not title:
        return None

    doi = str(work.get("doi") or "").strip() or None
    landing = str(((work.get("primary_location") or {}).get("landing_page_url")) or "").strip()
    url = doi or landing or f"https://openalex.org/{openalex_id}"

    authors = [
        str((authorship.get("author") or {}).get("display_name") or "").strip()
        for authorship in work.get("authorships") or []
        if isinstance(authorship, dict)
    ]

    tags: list[str] = []
    for key in ("topics", "keywords"):
        for entry in work.get(key) or []:
            name = str((entry or {}).get("display_name") or "").strip()
            if name and name not in tags:
                tags.append(name)

    open_access = work.get("open_access") or {}
    venue = _venue(work)
    published = _date(work.get("publication_date")) if work.get("publication_date") else None

    metadata: dict[str, Any] = {
        "provider": "openalex",
        "openalex_id": openalex_id,
        "doi": doi,
        "arxiv_id": _arxiv_id(work),
        "venue": venue,
        "year": work.get("publication_year"),
        "work_type": work.get("type"),
        "cited_by_count": int(work.get("cited_by_count") or 0),
        "is_open_access": bool(open_access.get("is_oa")),
        "open_access_status": open_access.get("oa_status"),
        "open_access_pdf_url": _open_access_pdf(work),
        "landing_page_url": landing or None,
    }

    try:
        return ResearchItem(
            id=openalex_id,
            title=title,
            description=_abstract(work) or None,
            authors=[name for name in authors if name],
            source="openalex",
            url=url,
            published=published,
            updated=_date(work.get("updated_date")) if work.get("updated_date") else None,
            tags=tags[:8],
            conference=venue,
            metadata=metadata,
        )
    except Exception:
        # Skip records with malformed URLs rather than failing the search.
        return None


_OPENALEX_ID_RE = re.compile(r"^W\d+$", re.IGNORECASE)


def get_openalex_work(openalex_id: str) -> dict[str, Any]:
    """Fetch one work by its OpenAlex ID (e.g. ``W4389519118``).

    Used by paper ingestion so that download URLs come from OpenAlex itself
    rather than from client-supplied metadata.
    """
    work_id = _short_id(openalex_id)
    if not _OPENALEX_ID_RE.match(work_id):
        raise ValueError(f"Invalid OpenAlex work ID: {openalex_id}")

    params: dict[str, Any] = {"select": _WORK_FIELDS}
    api_key = os.getenv("OPENALEX_API_KEY", "").strip()
    if api_key:
        params["api_key"] = api_key

    text = get(
        f"{OPENALEX_WORKS_URL}/{work_id.upper()}",
        params=params,
        headers={"User-Agent": "SmartResearchDashboard/0.1 (research project)"},
        timeout=20.0,
        retries=1,
        backoff=2.0,
    )
    return json.loads(text)


def search_openalex_works(
    query: str,
    max_results: int = 20,
    open_access_only: bool = False,
    from_year: int | None = None,
    sort: str | None = None,
):
    """Search all scholarly works in OpenAlex (journals, conferences,
    preprints, books, theses) from every publisher and field."""
    if not query.strip():
        raise ValueError("query must not be empty")

    filters = ["is_paratext:false"]
    if open_access_only:
        filters.append("is_oa:true")
    if from_year:
        filters.append(f"from_publication_date:{int(from_year)}-01-01")

    params: dict[str, Any] = {
        "search": query,
        "filter": ",".join(filters),
        "per-page": max(1, min(int(max_results), 50)),
        "select": _WORK_FIELDS,
    }
    if sort:
        params["sort"] = sort

    works = _fetch_works(params)

    items = []
    for work in works:
        item = openalex_work_to_item(work)
        if item is not None:
            items.append(item)
    return items
