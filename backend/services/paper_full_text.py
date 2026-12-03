"""
Finding a free, legal full text for a paper from OpenAlex.

Tried in order, stopping at the first that works:

1. every open-access PDF OpenAlex lists (``open_access_pdf``);
2. the PubMed Central full text, from Europe PMC or NCBI (both are open APIs
   and return the article as XML, which is converted to plain text);
3. an arXiv preprint with exactly the same title and a matching author.

No database access, so it can be tested on its own.
"""

from __future__ import annotations

import re
import unicodedata
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from typing import Any, Callable
from urllib.request import Request, urlopen

from backend.services.open_access_pdf import (
    _describe_failure,
    _download_first_available_pdf,
    _download_open_access_pdf,
    _open_access_pdfs,
)

PMC_TIMEOUT_SECONDS = 40
MIN_FULL_TEXT_CHARS = 5000  # Shorter "full texts" are usually just front matter.
USER_AGENT = "SmartResearchDashboard/0.1 (research project; open-access full text)"


@dataclass
class FullText:
    raw_bytes: bytes
    content_type: str  # "application/pdf" or "text/plain"
    url: str
    origin: str  # Shown to the user, e.g. "PubMed Central".
    extension: str  # ".pdf" or "_pmc.txt"


# ------------------------------------------------------------------
# PubMed Central
# ------------------------------------------------------------------

def pmc_id(work: dict[str, Any]) -> str | None:
    """The PMC identifier (e.g. "PMC7032036"), if OpenAlex knows one."""
    candidates = [str((work.get("ids") or {}).get("pmcid") or "")]
    for location in work.get("locations") or []:
        if isinstance(location, dict):
            candidates += [
                str(location.get("landing_page_url") or ""),
                str(location.get("pdf_url") or ""),
            ]
    for candidate in candidates:
        match = re.search(r"PMC(\d+)", candidate, re.I) or re.search(
            r"/pmc/articles/(\d+)", candidate
        )
        if match:
            return f"PMC{match.group(1)}"
    return None


def pmc_sources(pmcid: str) -> list[str]:
    number = pmcid[3:]
    return [
        f"https://www.ebi.ac.uk/europepmc/webservices/rest/{pmcid}/fullTextXML",
        f"https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi?db=pmc&id={number}",
    ]


def _fetch_xml(url: str) -> bytes:
    request = Request(url, headers={"User-Agent": USER_AGENT})
    with urlopen(request, timeout=PMC_TIMEOUT_SECONDS) as response:
        return response.read()


def _clean(element: ET.Element) -> str:
    return " ".join("".join(element.itertext()).split())


def jats_to_text(xml: bytes) -> str | None:
    """Convert a JATS article (the PMC format) to headed plain text."""
    root = ET.fromstring(xml)
    body = root.find(".//body")
    if body is None:  # Publisher allows metadata only.
        return None

    out: list[str] = []
    title = root.find(".//article-meta//article-title")
    if title is not None:
        out += [f"# {_clean(title)}", ""]
    abstract = root.find(".//article-meta//abstract")
    if abstract is not None:
        out += ["## Abstract", "", _clean(abstract), ""]

    def walk(section: ET.Element, depth: int) -> None:
        heading = section.find("title")
        if heading is not None and _clean(heading):
            out.extend(["#" * min(depth, 6) + " " + _clean(heading), ""])
        for child in section:
            if child.tag == "p":
                out.extend([_clean(child), ""])
            elif child.tag == "sec":
                walk(child, depth + 1)

    for child in body:
        if child.tag == "sec":
            walk(child, 2)
        elif child.tag == "p":
            out.extend([_clean(child), ""])
    return "\n".join(out).strip()


def fetch_pmc_text(
    pmcid: str,
    fetch: Callable[[str], bytes] = _fetch_xml,
) -> tuple[str | None, str | None, list[str]]:
    """Returns (text, source URL, failures)."""
    failures: list[str] = []
    for url in pmc_sources(pmcid):
        try:
            text = jats_to_text(fetch(url))
        except Exception as exc:
            failures.append(_describe_failure(url, exc))
            continue
        if text and len(text) >= MIN_FULL_TEXT_CHARS:
            return text, url, failures
        failures.append(f"{url.split('/')[2]} has no full text for {pmcid}")
    return None, None, failures


# ------------------------------------------------------------------
# arXiv preprint
# ------------------------------------------------------------------

def _tokens(text: str) -> list[str]:
    folded = unicodedata.normalize("NFKD", text or "").lower()
    return re.findall(r"[a-z0-9]+", folded)


def _surname(name: str) -> str:
    parts = _tokens(name)
    return parts[-1] if parts else ""


def _search_arxiv_titles(query: str) -> list[Any]:
    from src.collectors.arxiv import fetch_arxiv_xml, parse_arxiv_response

    return parse_arxiv_response(fetch_arxiv_xml(query, max_results=5))


def find_arxiv_preprint(
    work: dict[str, Any],
    search: Callable[[str], list[Any]] = _search_arxiv_titles,
) -> str | None:
    """arXiv ID of a preprint with the same title and at least one shared author surname."""
    title_tokens = _tokens(str(work.get("display_name") or work.get("title") or ""))
    if len(title_tokens) < 4:  # Short titles ("Protein structure prediction") are ambiguous.
        return None

    surnames = {
        _surname(str((a.get("author") or {}).get("display_name") or ""))
        for a in work.get("authorships") or []
        if isinstance(a, dict)
    } - {""}
    if not surnames:
        return None

    query = 'ti:"' + " ".join(title_tokens[:20]) + '"'
    for paper in search(query):
        if _tokens(paper.title) != title_tokens:
            continue
        if not surnames & {_surname(a) for a in paper.authors}:
            continue
        arxiv_id = str(paper.id).rsplit("/abs/", 1)[-1]
        return re.sub(r"v\d+$", "", arxiv_id)
    return None


# ------------------------------------------------------------------
# All sources
# ------------------------------------------------------------------

def fetch_full_text(
    work: dict[str, Any],
    download_pdf: Callable[[str], bytes] = _download_open_access_pdf,
    fetch_xml: Callable[[str], bytes] = _fetch_xml,
    search_arxiv: Callable[[str], list[Any]] = _search_arxiv_titles,
    pause: Callable[[float], None] | None = None,
) -> tuple[FullText | None, list[str]]:
    """Returns (the first full text found, plain-language failures of the sources tried)."""
    failures: list[str] = []
    kwargs = {"pause": pause} if pause else {}

    # 1. Open-access PDFs.
    urls = _open_access_pdfs(work)
    if urls:
        data, url, pdf_failures = _download_first_available_pdf(urls, download_pdf, **kwargs)
        failures += pdf_failures
        if data is not None:
            return FullText(data, "application/pdf", url, "open-access PDF", ".pdf"), failures

    # 2. PubMed Central.
    pmcid = pmc_id(work)
    if pmcid:
        text, url, pmc_failures = fetch_pmc_text(pmcid, fetch_xml)
        failures += pmc_failures
        if text:
            return FullText(text.encode("utf-8"), "text/plain", url, "PubMed Central", "_pmc.txt"), failures

    # 3. arXiv preprint.
    try:
        arxiv_id = find_arxiv_preprint(work, search_arxiv)
    except Exception as exc:
        arxiv_id = None
        failures.append(f"the arXiv search failed ({type(exc).__name__})")
    if arxiv_id:
        url = f"https://arxiv.org/pdf/{arxiv_id}"
        data, _, pdf_failures = _download_first_available_pdf([url], download_pdf, **kwargs)
        failures += pdf_failures
        if data is not None:
            return FullText(data, "application/pdf", url, f"arXiv preprint {arxiv_id}", ".pdf"), failures

    return None, failures


def unavailable_reason(failures: list[str]) -> str:
    if not failures:
        return (
            "No free copy of the full text was found (no open-access PDF, "
            "PubMed Central copy or arXiv preprint)."
        )
    return "The full text could not be downloaded: " + "; ".join(failures) + "."
