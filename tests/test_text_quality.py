from src.services.document_rag.document_chunker import UploadedDocumentChunker
from src.services.document_rag.text_quality import (
    chunk_quality_report,
    clean_pdf_pages,
    dehyphenate,
    fix_ligatures,
)


# ---------------------------------------------------------------------------
# PDF text cleaning
# ---------------------------------------------------------------------------


def test_ligatures_are_replaced_with_plain_letters():
    assert fix_ligatures("eﬃcient ﬁne-tuning of ﬂows") == "efficient fine-tuning of flows"


def test_words_hyphenated_across_lines_are_joined():
    assert dehyphenate("memory consump-\ntion during") == "memory consumption during"


def test_real_compound_at_line_end_is_kept():
    # Uppercase continuation: a genuine compound, not a broken word.
    assert dehyphenate("state-\nOf") == "state-\nOf"


def test_running_headers_and_page_numbers_are_removed():
    pages = [
        f"Efficient Transformers: A Survey\nBody text of page {n}.\nMore content here.\n{n}"
        for n in range(1, 7)
    ]

    cleaned = clean_pdf_pages(pages)

    for n, page in enumerate(cleaned, start=1):
        assert "Efficient Transformers: A Survey" not in page
        assert f"Body text of page {n}." in page
        assert not page.rstrip().endswith(f"\n{n}")


def test_header_detection_needs_repetition_across_pages():
    pages = ["Unique title\nSome text.", "Another heading\nOther text.", "Third\nMore."]
    assert clean_pdf_pages(pages)[0].startswith("Unique title")


# ---------------------------------------------------------------------------
# Chunker overlap
# ---------------------------------------------------------------------------


def _chunker():
    return UploadedDocumentChunker(
        target_chars=600, max_chars=900, overlap_chars=150, min_chunk_chars=20
    )


def _document(text: str):
    return {"document_id": "doc", "filename": "doc.pdf", "content": text}


def _long_text(paragraphs: int = 12) -> str:
    return "\n\n".join(
        " ".join(
            f"Sentence {p}.{s} explains an idea about efficient attention in transformers."
            for s in range(6)
        )
        for p in range(paragraphs)
    )


def test_chunks_contain_no_duplicated_text():
    chunks = _chunker().chunk_documents([_document(_long_text())])

    report = chunk_quality_report(chunks)

    assert report["chunks"] > 3
    assert report["pct_with_repeated_text"] == 0.0


def test_long_paragraph_gets_overlap_only_once():
    # One very long paragraph exercises _split_long_block, which previously
    # added overlap itself and then again in _make_pieces.
    paragraph = " ".join(f"Clause {i} discusses locality sensitive hashing." for i in range(80))
    chunks = _chunker().chunk_documents([_document(paragraph)])

    assert len(chunks) > 2
    assert chunk_quality_report(chunks)["pct_with_repeated_text"] == 0.0


def test_overlap_starts_at_a_word_boundary():
    chunks = _chunker().chunk_documents([_document(_long_text())])

    for chunk in chunks[1:]:
        first_word = chunk["content"].split()[0]
        # Every word in the text is a whole token like "Sentence", "3.2",
        # "explains" ... never a fragment such as "ntence" or "plains".
        assert first_word in _long_text(), first_word
        assert chunk["content"][0] != " "


def test_window_split_never_cuts_words():
    chunker = _chunker()
    text = " ".join(["transformer"] * 400)  # no sentence boundaries at all

    pieces = chunker._window_split(text)

    assert len(pieces) > 1
    assert all(len(piece) <= chunker.max_chars for piece in pieces)
    assert all(word == "transformer" for piece in pieces for word in piece.split())


def test_quality_report_flags_known_problems():
    bad = ["eﬃcient " * 30, "consump-\ntion " + "x" * 300, ("repeat me please " * 10) * 2]
    report = chunk_quality_report(bad)

    assert report["pct_with_ligature_artifacts"] > 0
    assert report["pct_with_hyphenation_breaks"] > 0
    assert report["pct_with_repeated_text"] > 0


# ---------------------------------------------------------------------------
# Accents and arXiv stamps
# ---------------------------------------------------------------------------


def test_spacing_accent_before_letter_is_composed():
    from src.services.document_rag.text_quality import fix_accents

    assert fix_accents("The recent Nystr¨ omformer") == "The recent Nyströmformer"


def test_spacing_accent_after_vowel_is_composed():
    from src.services.document_rag.text_quality import fix_accents

    assert fix_accents("Nystro¨m and Se´bastien") == "Nyström and Sébastien"


def test_arxiv_margin_stamp_is_removed():
    from src.services.document_rag.text_quality import remove_arxiv_stamps

    text = "et al., 2020).\narXiv:2009.06732v3 [cs.LG] 14 Mar 2022\nNext paragraph"

    assert "arXiv:2009.06732" not in remove_arxiv_stamps(text)
    assert "Next paragraph" in remove_arxiv_stamps(text)


def test_arxiv_citation_in_body_text_is_kept():
    from src.services.document_rag.text_quality import remove_arxiv_stamps

    # A reference to a paper, not a margin stamp (no category/date).
    text = "see arXiv:2009.06732 for details"
    assert remove_arxiv_stamps(text) == text
