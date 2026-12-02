# Benchmark datasets

| File | Contents |
|---|---|
| `document_retrieval_eval_dataset.json` | Benchmark v1: 32 questions over the final-year project report (page-level gold labels). |
| `benchmark_v2.json` | Benchmark v2: the 32 v1 questions plus 68 drafted questions over two arXiv surveys (100 total, 3 documents). |
| `benchmark_v2_review.csv` | Review sheet for the 68 drafted questions. |
| `fyp_report_chunks_v1.json` | Frozen chunks of the report (84 chunks, original chunker). |
| `efficient_transformers_survey_chunks_v1.json` | Frozen chunks of Tay et al., *Efficient Transformers: A Survey* (arXiv:2009.06732), 158 chunks, chunker after the data-quality fix. |
| `arxiv_2405_04404_chunks_v1.json` | Frozen chunks of *Vision Mamba: A Comprehensive Survey and Taxonomy* (arXiv:2405.04404), 164 chunks, chunker after the data-quality fix. |
| `scikit_learn_retrieval_gold_v1.json` | Older GitHub/scikit-learn benchmark (separate track). |

Corpora are frozen: they are never re-chunked by the evaluation, and their
sha256 is recorded in every run. Note that the report corpus was produced by
the original chunker and the two survey corpora by the fixed chunker.

## How the v2 questions were created

1. An LLM read the full text of each paper (all chunks) and wrote questions of
   five types (overview, factual, methodology, comparison, limitation),
   paraphrased rather than copied from the text, without access to the
   retriever or its results.
2. For every gold page it supplied a verbatim quote; a script checked that
   each quote occurs on that page (68/68 passed) and that no question
   shares 5 or more consecutive words with its gold pages (0 flagged).
3. **Every drafted question has `status: "draft"` and is excluded from
   evaluation until a human verifies it.** The checks above prove the
   evidence exists; they do not prove that the question is sensible, that
   the gold pages are complete, or that the query type is right.

## Verifying the drafts

Open `benchmark_v2_review.csv` (Excel or Google Sheets). For each row:

1. Read the question and the evidence quotes. Open the paper at those pages
   if needed (arXiv:2009.06732 and arXiv:2405.04404).
2. Check: is the question clear and answerable from the paper? Are the gold
   pages **all** the pages that answer it, and only those? Is the query type
   right? Rows with a `note` are ones the drafter was unsure about.
3. Fill in `decision`: `verified` or `rejected`. If the pages or the type
   need fixing, put the corrected values in `corrected_gold_pages`
   (e.g. `8 9 18`) or `corrected_query_type`, and still mark `verified`.
4. Save the CSV, then:

```bash
python -m evaluation.apply_review           # dry run
python -m evaluation.apply_review --write   # update benchmark_v2.json
python -m evaluation.run_benchmark --dataset evaluation/datasets/benchmark_v2.json
```

Do not look at retrieval results for a question before verifying it, so the
labels stay independent of the system being evaluated.

## Verification status of benchmark v2 (2026-12-02)

The 68 drafted questions were **reviewed by a separate LLM pass, not by a
human**: an independent reviewer re-read each paper in full, searched for
pages the drafter missed and rejected unclear questions. Result: 67 verified
(5 with corrected gold pages, 1 with a corrected query type), 1 rejected
(VM-OV04, section-layout question). Every reviewed question records
`review.reviewer = "independent LLM review (not human-verified)"`.

Results on v2 should therefore be reported as "LLM-drafted, independently
LLM-reviewed labels". The 32 v1 questions were written and labelled by the
author. Relevance rule: a page counts if its text alone provides the answer
or its core; for comparison questions, a page with the evidence for one side
of the comparison counts.
