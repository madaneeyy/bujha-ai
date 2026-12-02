"""
Text cleaning for extracted documents and data-quality metrics for chunks.

PDF text extraction produces systematic artefacts that hurt both retrieval
(duplicated or broken tokens distort BM25/TF-IDF and embeddings) and the
evidence shown to users:

* typographic ligatures ("eﬃcient" instead of "efficient");
* words hyphenated across line breaks ("consump-\\ntion");
* running headers/footers and page numbers repeated on every page.

``clean_pdf_pages`` removes these, and ``chunk_quality_report`` measures the
quality of a chunked document so that ingestion changes can be compared
before/after with numbers rather than impressions.
"""

from __future__ import annotations

import re
import unicodedata
from collections import Counter
from statistics import mean, median
from typing import Any, Dict, Iterable, List, Sequence

# Latin typographic ligatures (U+FB00-U+FB06) -> plain letters. Only these are
# mapped (not full NFKC), so superscripts/maths symbols are kept intact.
_LIGATURES = {
    "ﬀ": "ff",
    "ﬁ": "fi",
    "ﬂ": "fl",
    "ﬃ": "ffi",
    "ﬄ": "ffl",
    "ﬅ": "st",
    "ﬆ": "st",
}
_LIGATURE_RE = re.compile("[ﬀ-ﬆ]")

# "consump-\ntion" -> "consumption" (only lowercase continuations, so real
# hyphenated compounds at a line end such as "state-\nOf-the-art" are kept).
_HYPHEN_BREAK_RE = re.compile(r"([A-Za-z])-\n([a-z])")

_PAGE_NUMBER_RE = re.compile(r"^\s*(?:page\s*)?\d{1,4}\s*(?:of\s*\d{1,4})?\s*$", re.IGNORECASE)

# PDFs often store accented letters as a spacing accent plus the letter
# ("Nystr¨ omformer", "Nystro¨m"). Map spacing accents to combining marks so
# they can be composed back into one character ("Nyströmformer").
_SPACING_ACCENTS = {
    "¨": "̈",  # ¨ diaeresis
    "´": "́",  # ´ acute
    "ˆ": "̂",  # ˆ circumflex
    "˜": "̃",  # ˜ tilde
}
_ACCENT_BEFORE_RE = re.compile("([¨´ˆ˜]) ?([A-Za-z])")
_ACCENT_AFTER_RE = re.compile("([AEIOUaeiouNnCcYy])([¨´ˆ˜])(?=[a-z])")

# arXiv's identifier stamp printed in the page margin, e.g.
# "arXiv:2009.06732v3 [cs.LG] 14 Mar 2022".
_ARXIV_STAMP_RE = re.compile(
    r"arXiv:\d{4}\.\d{4,5}(?:v\d+)?\s*\[[^\]\n]{1,20}\]\s*\d{1,2}\s+[A-Z][a-z]{2}\s+\d{4}"
)


def fix_ligatures(text: str) -> str:
    return _LIGATURE_RE.sub(lambda match: _LIGATURES[match.group(0)], text)


def fix_accents(text: str) -> str:
    """Compose PDF spacing accents with their letter: "Nystr¨ om" -> "Nyström".

    An accent written directly after a vowel belongs to that vowel
    ("Nystro¨m", "Se´bastien"), so that form is handled first; otherwise the
    accent precedes its letter ("Nystr¨ om").
    """
    text = _ACCENT_AFTER_RE.sub(
        lambda m: unicodedata.normalize("NFC", m.group(1) + _SPACING_ACCENTS[m.group(2)]),
        text,
    )
    return _ACCENT_BEFORE_RE.sub(
        lambda m: unicodedata.normalize("NFC", m.group(2) + _SPACING_ACCENTS[m.group(1)]),
        text,
    )


def remove_arxiv_stamps(text: str) -> str:
    return _ARXIV_STAMP_RE.sub("", text)


def dehyphenate(text: str) -> str:
    return _HYPHEN_BREAK_RE.sub(r"\1\2", text)


def _line_signature(line: str) -> str:
    """Normalise a header/footer line so "Page 3" and "Page 4" match."""
    return re.sub(r"\d+", "#", line.strip().lower())


def clean_pdf_pages(pages: Sequence[str], edge_lines: int = 3) -> List[str]:
    """
    Clean the text of each PDF page.

    A line is treated as a running header/footer when it is short, appears
    within the first/last ``edge_lines`` lines of a page, and that same line
    (digits ignored) occurs on at least 30% of pages (minimum 3 pages).
    """
    split_pages = [
        fix_accents(remove_arxiv_stamps(fix_ligatures(page or ""))).splitlines()
        for page in pages
    ]
    page_count = len(split_pages)

    def edge_size(lines: List[str]) -> int:
        # On short pages (slides, title pages) only the very first/last line
        # can be a header/footer; otherwise body lines would be removed.
        return max(1, min(edge_lines, (len(lines) - 1) // 2))

    counts: Counter[str] = Counter()
    for lines in split_pages:
        size = edge_size(lines)
        edges = {
            _line_signature(line)
            for line in lines[:size] + lines[-size:]
            if line.strip() and len(line.strip()) <= 90
        }
        counts.update(edges)

    threshold = max(3, int(0.3 * page_count))
    repeated = {
        signature
        for signature, count in counts.items()
        if page_count >= 3 and count >= threshold
    }

    cleaned: List[str] = []
    for lines in split_pages:
        kept: List[str] = []
        last = len(lines) - 1
        size = edge_size(lines)
        for index, line in enumerate(lines):
            at_edge = index < size or index > last - size
            if at_edge and line.strip():
                if _line_signature(line) in repeated:
                    continue
                if _PAGE_NUMBER_RE.match(line):
                    continue
            kept.append(line)
        cleaned.append(dehyphenate("\n".join(kept)).strip())

    return cleaned


# ---------------------------------------------------------------------------
# Data-quality metrics
# ---------------------------------------------------------------------------


def _has_repeated_span(text: str, span: int = 80, step: int = 20) -> bool:
    """True if some span of ``span`` characters occurs twice in ``text``."""
    if len(text) < 2 * span:
        return False
    for start in range(0, len(text) - span, step):
        piece = text[start : start + span]
        if text.find(piece, start + 1) != -1:
            return True
    return False


def chunk_quality_report(chunks: Iterable[Dict[str, Any] | str]) -> Dict[str, Any]:
    """Data-quality metrics for the chunks of one document (or many)."""
    texts = [
        (chunk if isinstance(chunk, str) else str(chunk.get("content") or ""))
        for chunk in chunks
    ]
    texts = [text for text in texts if text.strip()]
    total = len(texts)
    if total == 0:
        return {"chunks": 0}

    lengths = [len(text) for text in texts]
    repeated = sum(1 for text in texts if _has_repeated_span(text))
    mid_word = sum(1 for text in texts if re.match(r"^[a-z]", text.lstrip()))
    ligatures = sum(1 for text in texts if _LIGATURE_RE.search(text))
    hyphen_breaks = sum(1 for text in texts if _HYPHEN_BREAK_RE.search(text))
    tiny = sum(1 for length in lengths if length < 200)

    def pct(count: int) -> float:
        return round(100.0 * count / total, 1)

    return {
        "chunks": total,
        "chars_mean": round(mean(lengths)),
        "chars_median": round(median(lengths)),
        "chars_min": min(lengths),
        "chars_max": max(lengths),
        "pct_with_repeated_text": pct(repeated),
        "pct_starting_mid_sentence": pct(mid_word),
        "pct_with_ligature_artifacts": pct(ligatures),
        "pct_with_hyphenation_breaks": pct(hyphen_breaks),
        "pct_under_200_chars": pct(tiny),
    }
