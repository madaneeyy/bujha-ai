# Bujha AI

### Smart Research Dashboard

Bujha AI is a full-stack research workspace. You collect papers, uploaded
documents and GitHub repositories in a workspace, then ask questions that are
answered from retrieved evidence, with numbered citations you can inspect.

The project is also an exercise in **measured retrieval engineering**. Every
retrieval component was evaluated on frozen benchmarks with confidence
intervals. Components that did not help were removed or switched off, and
the results are reported as measured, including regressions and negative
results.

![Research chat with cited evidence](screenshots/chat.png)

---

## Results at a glance

| What was measured | Benchmark | Result |
|---|---|---|
| **Document retrieval**, live site (no reranker, 512 MB host) | 99 questions, 3 documents | MRR 0.735, Recall@5 0.793 |
| **Document retrieval**, best configuration (with int8 cross-encoder reranker) | same | MRR 0.848, Recall@5 0.784 |
| **GitHub repository retrieval**, before → after | 200 questions, 20 pinned repositories | Hit@5 0.355 → 0.580, MRR 0.276 → 0.446 |
| **Answer grounding** (LLM judge from a different model family) | 32 answers, 149 claims | 100% of answers cite evidence, 0 invalid citations, 1.8% of cited claims unsupported |
| **PDF ingestion quality** | 6 live documents, 547 chunks | chunks with duplicated text: 30–36% → ~0% |

Details, protocols and limitations are in [Evaluation](#evaluation).

---

## Features

**Research discovery:** search across
[OpenAlex](https://openalex.org/) (shown as "Publications": journals,
conferences and preprints), [arXiv](https://arxiv.org/),
[GitHub](https://github.com/), Papers With Code and
[Hugging Face](https://huggingface.co/). Results are normalised into one
representation, de-duplicated across providers (by arXiv ID and DOI), and
can be sorted by relevance, date or citation count.

**Workspaces:** persistent collections of papers, uploaded documents,
repositories, models, chats and an activity log.

**Document ingestion:** PDF, DOCX, XLSX and PPTX. PDFs are cleaned
(ligatures, hyphenation, accents, running headers/footers, page numbers, arXiv
stamps) and split into structure-aware chunks with page and section
metadata. Open-access papers can be added straight from search results.

**Research chat:**
* streaming answers grounded in retrieved evidence;
* numbered citations linked to an evidence panel showing the cited passages;
* a notice when an answer was cut off.

**GitHub repositories as sources:** questions about a repository are
answered from the relevant files only (see the
[GitHub pipeline](#github-repository-pipeline)).

**Citations:** APA 7 and BibTeX for papers (DOI and venue when known).

**Operational endpoints:**
* `GET /metrics`: per-stage latency (p50 / p95 / max);
* `GET /llm/usage`: remaining Groq allowance, shown in the chat.

---

## Architecture

```text
React + TypeScript (Vercel)
        │  HTTP / JSON / server-sent events
        ▼
FastAPI backend (Render, 512 MB)
  ├── Research search ── OpenAlex · arXiv · GitHub · Papers With Code · Hugging Face
  ├── Workspaces, sources, chats, activity ── Supabase Postgres + Storage
  ├── Document RAG ── chunks + 384-d embeddings in Postgres (pgvector)
  ├── GitHub RAG ── GitHub REST API → file selection → chunking → hybrid retrieval
  └── Answer generation ── Groq (openai/gpt-oss-120b); Ollama for local development
```

### Document RAG pipeline

```text
question ─► query classification ─► query expansion
          ─► BM25 + TF-IDF + dense (MiniLM int8 / pgvector)
          ─► reciprocal-rank fusion (equal weights) + metadata score
          ─► query-aware filter ─► cross-encoder reranker (optional, int8)
          ─► MMR diversity ─► neighbour-chunk expansion ─► context budget
          ─► LLM with numbered evidence ─► answer with [n] citations
```

Embeddings use `fastembed` (ONNX) with the int8 `all-MiniLM-L6-v2`. That costs
less memory than PyTorch and fits the 512 MB host. The cross-encoder reranker
is the largest single quality gain (MRR −0.107 without it), but it is off on
the free host because of memory; the backend enables it automatically when at
least 1 GB is available.

### GitHub repository pipeline

```text
question ─► path selection   up to 24 files chosen from the repository tree:
                             legacy path matching fused (RRF) with BM25 over
                             stemmed path tokens, plus LLM-suggested file names;
                             primary source ranked above tests/examples/docs
          ─► content selection  fetch candidates, keep the 5 most relevant files
          ─► chunking + hybrid BM25/dense retrieval ─► top 5 chunks ─► LLM
```

The repository is never sent wholesale to the LLM. Each of the measured
improvements is behind an environment switch (`GITHUB_*` in `.env.example`).

---

## Evaluation

All benchmarks follow the same rules:
* frozen corpora and datasets, recorded by SHA-256;
* fixed seeds, with model names and versions recorded;
* paired bootstrap 95% confidence intervals (2,000 resamples);
* every number reported as measured.

Gold labels are never changed to improve a score.

### Document retrieval: [`evaluation/ABLATION.md`](evaluation/ABLATION.md)

The benchmark covers 99 questions on 3 documents with page-level gold
labels. 32 of them are author-labelled. The other 67 were drafted by an LLM
and independently reviewed by an LLM; **they are not human-verified**.

| Configuration | Recall@5 | MRR | nDCG@10 |
|---|---:|---:|---:|
| BM25 only | 0.697 | 0.720 | 0.708 |
| Dense only | 0.595 | 0.512 | 0.530 |
| BM25 + dense (RRF) | 0.714 | 0.722 | 0.705 |
| + cross-encoder reranker | 0.753 | 0.827 | 0.761 |
| Best measured (full pipeline, int8 reranker) | 0.784 | 0.848 | 0.797 |
| **Live site** (full pipeline, no reranker) | 0.793 | 0.735 | 0.730 |

Findings:
* **The reranker is the largest contributor.**
* **Two simplifications cost nothing:** the int8 reranker and equal-weight
  fusion perform the same as fp32 and hand-tuned weights, so both were
  adopted.
* **Query expansion shows no benefit.**
* **The rule-based query classifier is overfit:** it scores 100% on the
  questions it was developed on and about 40% on new documents.

### GitHub retrieval: [`evaluation/github_benchmark/GITHUB_RETRIEVAL.md`](evaluation/github_benchmark/GITHUB_RETRIEVAL.md)

The benchmark has 200 locked questions over 20 repositories pinned at fixed
commits (Python, JS/TS, C/C++, Go and Java). It runs the exact production
code path, with the GitHub API emulated offline from the checkouts. Each miss
is attributed to the stage that lost the gold file. All design decisions were
made on 10 repositories; the other 10 were held out.

| Held-out test (100 questions) | Hit@5 | MRR |
|---|---:|---:|
| Before | 0.27 | 0.210 |
| Path BM25 + primary-source preference + always 5 chunks | 0.41 | 0.317 |
| + LLM-suggested file names (deployed) | 0.56 | 0.424 |

* **Original bottleneck:** 107 of 129 misses happened before any file was
  read, at path selection. The retriever also returned only 1–3 of the 5
  requested chunks because of a similarity threshold.
* **The LLM step is partly memorisation.** Its benefit is inflated on famous
  repositories because the LLM may remember their file names. With the
  repository name withheld, about half of the Hit@5 gain remains. For
  arbitrary repositories, the defensible figure is 0.27 → 0.41.
* **Rejected changes:** a file-size prior, a larger candidate pool (worse,
  and more API calls) and content-stage re-ranking. None gave a reliable gain.

### Answer grounding: [`evaluation/GROUNDING.md`](evaluation/GROUNDING.md)

Answers from `gpt-oss-120b` are split into claims. A judge from a different
model family (`qwen3.8-27b`) checks each cited claim against the cited
passages.

* **Citations:** all 32 answers cite evidence, and no citation is invalid.
* **Support:** 64.5% of cited claims are fully supported (95% CI 50.5–77.9%),
  33.7% partially supported and 1.8% unsupported.
* **Main failure mode:** added specifics, i.e. plausible details that are not
  in the cited passage.
* **Caveat:** the judge has not been validated against human labels.

### Data quality: [`evaluation/DATA_QUALITY.md`](evaluation/DATA_QUALITY.md)

The chunker added the overlap between neighbouring chunks more than once, and
PDF artefacts reached the index. After the fix:
* **duplicated text:** 30–36% of chunks → ~0%;
* **ligature artefacts:** up to 68% → 0%;
* **hyphenation breaks:** up to 68% → 0%.

All live documents were re-processed and re-embedded.

### Reproducing

```bash
python -m evaluation.run_benchmark --dataset evaluation/datasets/benchmark_v2.json
python -m evaluation.run_grounding                      # needs an LLM API key
python -m evaluation.github_benchmark.fetch_repos       # ~1.3 GB, pinned commits
python -m evaluation.github_benchmark.run_github_benchmark --config legacy --config production
```

The GitHub benchmark's LLM suggestions are cached in the repository, so it
reproduces without an API key.

---

## Engineering for a free 512 MB host

The deployed backend runs on Render's free tier (512 MB RAM, 0.1 CPU).
Keeping it inside that budget shaped several decisions:

* **Lazy loading:** models and heavy libraries are imported on first use.
* **Lean embeddings:** quantised ONNX models (int8 MiniLM) instead of
  PyTorch, with a 256-token cap.
* **Memory guard:** the reranker only loads when the container's memory
  limit allows it.
* **Robust external APIs:** retries with backoff that honour `Retry-After`.
  arXiv results come through OpenAlex first, because arXiv's own API often
  blocks shared cloud IPs. An expired GitHub token falls back to anonymous
  access.
* **Graceful degradation:** optional steps such as LLM query expansion have
  a short timeout and fall back silently.
* **Observability:** per-stage latency at `/metrics`, LLM allowance at
  `/llm/usage`.
* **CI:** GitHub Actions runs the backend tests (163) and the frontend build
  on every push and pull request.

---

## Technology

| Area | Stack |
|---|---|
| Frontend | React 19, TypeScript, Vite, Tailwind CSS v4, react-markdown + KaTeX |
| Backend | Python 3.13, FastAPI, Pydantic, Requests/HTTPX |
| Retrieval | BM25 (rank-bm25), TF-IDF (scikit-learn), fastembed (ONNX): MiniLM embeddings and cross-encoder, Snowball stemming, RRF, MMR |
| Data | Supabase Postgres with pgvector, Supabase Storage |
| LLM | Groq `openai/gpt-oss-120b`; Ollama for local development |
| Documents | PyMuPDF, pypdf, python-docx, openpyxl, python-pptx |
| Quality | pytest, GitHub Actions, offline benchmarks with bootstrap CIs |

---

## Project structure

```text
backend/
  main.py                      API routes, /ask pipeline, settings
  services/                    LLM, metrics, GitHub settings and query expansion,
                               document storage, pgvector, paper ingestion
src/
  collectors/                  OpenAlex, arXiv, GitHub, Papers With Code, Hugging Face
  services/
    research.py                multi-source search, de-duplication, ranking
    document_rag/              chunker, PDF cleaning, retriever, evidence engine
    github/                    GitHub content service, path ranking
    github_rag/                chunker, hybrid retriever, embedding provider
evaluation/
  run_benchmark.py             document retrieval ablation
  run_grounding.py             claim-level grounding with an LLM judge
  github_benchmark/            GitHub retrieval benchmark (offline API, pinned repos)
  datasets/                    frozen corpora and question sets
  *.md                         write-ups: ABLATION, GROUNDING, DATA_QUALITY
frontend/src/                  React app (chat, evidence panel, discovery, workspaces)
scripts/                       document re-processing and embedding backfill
tests/                         unit tests (run in CI)
```

---

## Running locally

Prerequisites: Python 3.13 (the version CI uses), Node.js 22, a Supabase project,
and a Groq API key (or a local Ollama).

```bash
git clone https://github.com/madaneeyy/smart-research-dashboard.git
cd smart-research-dashboard

python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements-dev.txt

cp .env.example .env               # then fill in your own keys
uvicorn backend.main:app --reload

cd frontend
npm install
npm run dev
```

Run the tests with `python -m pytest -q`. Every setting is documented in
[`.env.example`](.env.example). Never commit `.env`.

---

## Limitations

* **Benchmarks are small:** document retrieval uses 3 documents, and 67 of
  its 99 questions are LLM-drafted and not human-verified. Single gold labels
  can mark a reasonable alternative answer as a miss.
* **The live site runs without the reranker**, the largest measured quality
  gain, because of the 512 MB memory limit.
* **GitHub retrieval** still misses mostly at path selection: it only reads
  files chosen by path. Large repositories such as Django and gRPC remain
  weak.
* **The grounding judge is not validated against human labels.** The
  generator still adds unsupported specifics in about a third of the cited
  claims.
* **The query classifier is rule-based** and does not generalise to new
  documents.
* **Latency on the free host** has not been benchmarked under load.

---

## Author

**Madan Pandey**: computer science graduate focused on information
retrieval, AI/ML and software engineering.

- GitHub: https://github.com/madaneeyy
- LinkedIn: https://www.linkedin.com/in/madaneeyy/

## License

MIT. See [LICENSE](LICENSE).
