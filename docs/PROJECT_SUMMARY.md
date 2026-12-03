# Bujha AI: project summary

**Madan Pandey** · github.com/madaneeyy/smart-research-dashboard · 2026

## What it is

A deployed research workspace. Users collect papers, uploaded documents and
GitHub repositories, then ask questions that are answered from retrieved
evidence with numbered citations. Stack: React and TypeScript frontend,
FastAPI backend, Postgres with pgvector, and an LLM through Groq. It runs on
free-tier hosting with **512 MB of RAM**.

## What I built

* **Hybrid retrieval pipelines** for documents and for code repositories:
  BM25, TF-IDF and dense embeddings fused with reciprocal-rank fusion, a
  cross-encoder reranker, MMR diversity and neighbour expansion.
* **Data ingestion and quality:** PDF cleaning (ligatures, hyphenation,
  running headers) and structure-aware chunking. I found and fixed a chunker
  bug that duplicated text in 30–36% of chunks, then re-processed and
  re-embedded all stored documents.
* **Evaluation infrastructure:**
  * frozen benchmarks with SHA-256-pinned corpora and paired bootstrap
    confidence intervals;
  * a claim-level grounding check in which an LLM judge from a different
    model family verifies each cited claim;
  * an offline benchmark for code retrieval that replays the GitHub API from
    20 repositories pinned at fixed commits, so results are reproducible.
* **Engineering under constraints:** quantised ONNX models instead of
  PyTorch, lazy loading, a memory guard for the reranker, retries and
  fallbacks for external APIs, per-stage latency metrics, and CI with 163
  tests.

## Measured results

* **Ablation on document retrieval** (99 questions): the cross-encoder
  reranker is the largest gain (MRR 0.735 → 0.848). Two simplifications, an
  int8 model and equal-weight fusion, cost nothing measurable and were
  adopted. Query expansion showed no benefit.
* **Code retrieval** (200 questions, 20 repositories): file-level Hit@5 rose
  from 0.355 to 0.580. On held-out repositories, Hit@5 went 0.27 → 0.41
  without any LLM step and 0.27 → 0.56 with LLM-suggested file names.
* **Grounding:** every answer cites evidence and no citation is invalid. Only
  1.8% of cited claims are unsupported, but about a third are only partially
  supported, mostly because the model adds plausible details.

## What I learned

* **Measure before optimising.** Per-stage failure attribution showed that
  83% of code-retrieval misses happened before a single file was read. That
  redirected the work away from the ranking model and towards file selection.
* **Guard against overfitting my own benchmark.** A rule-based query
  classifier scored 100% on the questions it was built on and about 40% on
  new documents. After that I chose changes on a development split and
  confirmed them on held-out data.
* **Check for confounds.** An LLM step looked strong, but a control run with
  the repository name hidden showed that much of its gain came from the
  model remembering famous projects. I report both numbers.
* **Report negative results.** Several plausible ideas were measured and
  rejected: query expansion, a file-size prior, a larger candidate pool and
  content re-ranking.

## Limitations I document

* **Small benchmarks:** the document set covers 3 documents, and two thirds
  of its questions are LLM-drafted and not human-verified.
* **No reranker on the free host,** because of memory.
* **The grounding judge has not been validated** against human labels.
