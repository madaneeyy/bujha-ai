# Document ingestion: data-quality fix (2026-12-02)

## Problem

Inspecting the evidence shown in chat revealed systematic defects in the
stored chunks of uploaded/arXiv PDFs:

* **Duplicated text inside chunks.** The chunker added the overlap between
  neighbouring chunks more than once: `_add_overlap` copied the tail of the
  previous chunk *after* it had already received its own overlap, long
  paragraphs received overlap in both `_split_long_block` and `_make_pieces`,
  and the character-window fallback overlapped again.
* **Chunks starting mid-word** (overlap cut at a fixed character offset).
* **PDF extraction artefacts:** ligatures (`eﬃcient`), words hyphenated
  across lines (`consump-\ntion`), spacing accents (`Nystr¨ omformer`),
  running headers/footers, page numbers and arXiv margin stamps.

These distort lexical scoring (BM25/TF-IDF), embeddings, and the context sent
to the LLM, and they make the evidence shown to users hard to read.

## Fix

* `src/services/document_rag/text_quality.py`: PDF page cleaning (ligatures,
  de-hyphenation, accent composition, running header/footer and page-number
  removal, arXiv stamp removal) and `chunk_quality_report` metrics.
* `src/services/document_rag/document_chunker.py`: overlap added exactly once,
  from the original previous piece, starting at a sentence or word boundary;
  window splitting at whitespace without its own overlap.
* `scripts/reprocess_documents.py`: re-extracts and re-chunks stored documents
  (dry run by default; restores previous chunks if writing fails) and
  re-embeds them for pgvector.
* Unit tests: `tests/test_text_quality.py`.

## Measured effect

Percentages are the share of a document's chunks with the defect, measured by
`chunk_quality_report` on the chunks stored before the fix and on the chunks
produced by the fixed pipeline (same chunker settings as production:
target 1000, max 1600, overlap 180 characters).

| Document | Chunks | Repeated text | Ligature artefacts | Hyphenation breaks | Starts mid-sentence |
|---|---|---|---|---|---|
| 2009.06732 (Efficient Transformers survey) | 161 → 158 | 30.4% → 0.0% | 68.3% → 0.0% | 49.1% → 0.0% | 25.5% → 15.8% |
| 2405.04404 | 173 → 164 | 35.8% → 0.6% | 0.0% → 0.0% | 68.2% → 0.0% | 28.3% → 11.0% |
| 2406.07537 | 71 → 71 | 31.0% → 0.0% | 0.0% → 0.0% | 14.1% → 0.0% | 26.8% → 9.9% |
| Final Year Project Report | 83 → 82 | 8.4% → 0.0% | 0.0% → 0.0% | 7.2% → 0.0% | **7.2% → 12.2%** |
| Megatron-LM research companion | 20 → 20 | 0.0% → 0.0% | 0.0% → 0.0% | 0.0% → 0.0% | 0.0% → 0.0% |
| Red-teaming packet | 52 → 52 | 0.0% → 0.0% | 0.0% → 0.0% | 0.0% → 0.0% | 3.8% → 3.8% |

All 547 resulting chunks were re-embedded (0 missing embeddings).
`data_quality_report.json` holds the per-document output of the final run
(for the survey, that run started from an already-fixed state; the "before"
column above for the survey comes from the first measurement).

## Limitations

* "Starts mid-sentence" is a proxy (a chunk beginning with a lowercase
  letter). Chunks now always start at a word boundary, but can still start
  mid-sentence when the PDF breaks a sentence across a paragraph or a page;
  for the Final Year Project Report this proxy **increased** (7.2% → 12.2%).
* Rare encodings are not handled, e.g. a diaeresis over a dotless `ı`
  (`na¨ıve`).
* The effect of the fix on retrieval metrics has not been measured yet; the
  retrieval benchmark uses a frozen chunk file and is re-run separately.
