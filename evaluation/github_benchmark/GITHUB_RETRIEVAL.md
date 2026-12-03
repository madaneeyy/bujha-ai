# GitHub repository retrieval: evaluation and improvements

How well does the deployed pipeline find the right files when a user asks a
question about a GitHub repository, where does it fail, and which changes
help? All numbers below are measured, not estimated; regressions and
negative results are reported as found.

## Summary

| 200 queries, 20 repositories | Hit@5 | Recall@5 | MRR | Gold file fetched at all |
|---|---:|---:|---:|---:|
| Before (legacy pipeline) | 0.355 | 0.338 | 0.276 | 0.408 |
| **After (deployed default)** | **0.580** | **0.558** | **0.446** | **0.623** |
| Paired difference, 95% CI | +0.225 [+0.16, +0.29] | +0.220 [+0.16, +0.29] | +0.170 [+0.12, +0.22] | +0.215 [+0.16, +0.28] |

On the 100 held-out queries (repositories never inspected while choosing the
changes), Hit@5 went from 0.27 to 0.56 and MRR from 0.210 to 0.424.

**Caveat:** about half of that gain comes from an LLM step (step 4 below)
whose benefit is inflated on famous repositories, because the LLM may
remember their file names. Without it, the three non-LLM changes alone
raised held-out Hit@5 from 0.27 to 0.41 (MRR 0.210 → 0.317).

## Benchmark and protocol

* **Queries:** the locked E13 benchmark: 200 questions, 10 per repository,
  over 20 open-source repositories (Python, JavaScript/TypeScript, C, C++,
  Go and Java; for example Flask, Django, Spring, gRPC and Hugo). Gold labels are
  file paths. Questions were written without file names, paths or symbols
  (`queries_v1.json`, sha256 `3aef135f…`, unchanged).
* **Repositories:** pinned at the commits in `repositories.json`;
  `fetch_repos.py` checks them out (shallow fetch, about 1.3 GB).
* **Exact production code path:** `build_github_documents` →
  `DocumentChunker` → `HybridRetriever.retrieve(top_k=5)`, as in `POST /ask`.
  The GitHub REST API is served offline from the pinned checkouts
  (`offline_github.py`, including GitHub's 1 MB Contents-API limit), so a run
  never depends on the live API, rate limits or repository drift.
* **Metrics** are file-level: chunks of one file collapse to one result.
  The pipeline has three stages, and each miss is attributed to the stage
  that lost the gold file:
  1. **path selection:** up to 24 candidate files are chosen from paths alone;
  2. **content selection:** those files are fetched, re-scored, and the top 5 kept;
  3. **ranking:** the retriever returns 5 chunks from those files.
* **Split (fixed before any result was seen):** odd-numbered repositories =
  **dev** (all analysis and choices), even-numbered = **test** (held out).
  The test split was used twice: once for the round-1 decision and once for
  round 2. Each time the candidate configurations were named before the run.
* **Statistics:** paired bootstrap 95% CIs (2,000 resamples, seed 42).
* **Reproducibility:** reruns reproduce acquisition and Hit@5 exactly. One
  ranking-stage tie-flip per ~100 queries was observed between separate
  processes (embedding batch numerics near a threshold; MRR ±0.005), so
  configurations are always compared within the same run.

```
python -m evaluation.github_benchmark.fetch_repos
python -m evaluation.github_benchmark.run_github_benchmark --config legacy --config production
python -m evaluation.github_benchmark.run_github_benchmark --list
```

## Baseline diagnosis (legacy pipeline, all 200 queries)

Hit@5 0.355, MRR 0.276. Of 129 misses, **107 were at path selection**
(the gold file was never even a candidate), 9 at content selection and 13 at
ranking. On the dev failures:

1. **No morphology in path matching:** "routing" did not match
   `RouterFunctions`, and "binding" did not match `DataBinder`.
2. **One exact word beat several concepts:** "lifecycle processor" ranked
   `Lifecycle.java` above `DefaultLifecycleProcessor.java`.
3. **Tests, fixtures, samples and docs** filled the 24 candidate slots.
4. **The retriever returned only 1–3 of the 5 requested chunks** (3.5 on
   average): a semantic filter drops chunks under 0.30 cosine similarity,
   which code rarely reaches against a natural-language question with the
   current MiniLM model. The LLM therefore often answered from one chunk.

## Changes (each behind a switch; see `.env.example`)

| # | Change | Setting |
|---|---|---|
| 1 | Path ranking: RRF of the legacy matcher and **BM25 over stemmed path tokens** (camelCase split, file name counted twice, IDF from the repository's own paths) | `GITHUB_PATH_RANKING=fused` |
| 2 | **Prefer primary source** over tests/examples/benchmarks/docs unless the question asks for them | `GITHUB_PREFER_PRIMARY_FILES=true` |
| 3 | **Return top_k chunks** (semantic relevance filter off) | `GITHUB_RELEVANCE_FILTER=false` |
| 4 | **LLM-suggested file names**: one extra LLM call proposes likely file/class/directory names from the question and the repository layout; used for file selection only, 8 s timeout, silent fallback | `GITHUB_QUERY_EXPANSION=true` |

None needs a new dependency (stemming uses `py-rust-stemmers`, already
installed with fastembed) or more GitHub API calls. Change 4 adds one LLM
call per GitHub question.

## Results

### Round 1: non-LLM changes (dev, 100 queries)

| Config | Hit@5 | MRR | Δ Hit@5 vs legacy |
|---|---:|---:|---:|
| legacy | 0.44 | 0.343 | |
| 1 path ranking | 0.44 | 0.343 | +0.00 |
| 2 prefer primary | 0.45 | 0.343 | +0.01 |
| 3 top_k chunks | 0.48 | 0.361 | +0.04 [+0.01, +0.08] * |
| 1 + 2 | 0.50 | 0.385 | +0.06 [−0.01, +0.13] |
| **1 + 2 + 3** | **0.53** | **0.398** | **+0.09 [+0.02, +0.17] \*** |

Changes 1 and 2 only help together: path BM25 brings in more candidates,
which then need the role preference to beat tests and docs.

### Round 1: held-out test (100 queries)

| Config | Hit@5 | MRR | Δ Hit@5 | Δ MRR |
|---|---:|---:|---:|---:|
| legacy | 0.27 | 0.210 | | |
| 1 + 2 + 3 | 0.41 | 0.317 | +0.14 [+0.06, +0.22] * | +0.107 [+0.04, +0.18] * |

### Round 2: further options (dev, on top of 1 + 2 + 3)

| Option | Hit@5 | MRR | Δ Hit@5 vs 1+2+3 | Decision |
|---|---:|---:|---:|---|
| Fused content-stage ranking (BM25 over fetched text) | 0.55 | 0.426 | +0.02 [−0.03, +0.07] | rejected: no reliable gain; −0.01 on test |
| File-size prior, weight 0.5 / 1.0 | 0.52 / 0.54 | 0.387 / 0.397 | −0.01 / +0.01 | rejected: no reliable gain |
| 40 path candidates instead of 24 | 0.51 | 0.378 | −0.02 | rejected: worse and +16 API calls per question |
| **4 LLM-suggested file names** | **0.60** | **0.473** | +0.07 [−0.01, +0.15] (Δ MRR +0.075 [+0.007, +0.144] \*) | adopted |

### Round 2: held-out test

| Config | Hit@5 | MRR | Δ Hit@5 vs 1+2+3 | Δ MRR vs 1+2+3 |
|---|---:|---:|---:|---:|
| 1 + 2 + 3 | 0.41 | 0.317 | | |
| **1 + 2 + 3 + 4 (deployed)** | **0.56** | **0.424** | +0.15 [+0.06, +0.24] * | +0.107 [+0.03, +0.19] * |

Stage breakdown on test (legacy → deployed): path-selection misses 65 → 33,
content-selection misses 2 → 6, ranking misses 6 → 5; chunks returned per
question 3.9 → 5.0.

### How much of change 4 is memorisation?

In 66 of 100 dev queries, at least one LLM-suggested term names the gold file
itself (those queries reach Hit@5 0.77; the other 34 reach 0.27). On famous
repositories that is probably recall from training data, which would not
carry over to an unfamiliar codebase. A control run with the repository name
and description withheld (layout only) on dev:

| Dev, Δ vs 1+2+3 | Gold fetched | Hit@5 | MRR |
|---|---:|---:|---:|
| LLM, repository named (deployed) | +0.10 [+0.03, +0.18] * | +0.07 [−0.01, +0.15] | +0.075 [+0.007, +0.144] * |
| LLM, name withheld | +0.085 [0.00, +0.17] | +0.04 [−0.05, +0.13] | +0.014 [−0.06, +0.09] |

Inferring names from the folder layout alone still gets more correct files
fetched, but most of the ranking gain needs the repository's identity. Even
the layout-only figure is an upper bound for unfamiliar code (`src/flask/`
gives the project away). **For claims about arbitrary repositories, use the
non-LLM result (held-out Hit@5 0.27 → 0.41).** The test-split control is
incomplete: Groq's free-tier rate limit stopped it after 17 of 100 queries.
Cached expansions are kept in `expansions_anonymous_v1.json`, so it can be
resumed.

For the product, the deployed default keeps change 4 on: users mostly ask
about well-known public repositories, where recalling real file names is a
genuine benefit.

## Limitations

* **Path selection remains the main bottleneck** (33 of 44 held-out misses):
  the pipeline only sees the files it chose by path. Django and gRPC are
  still the weakest repositories. A real fix needs a content index of each
  repository, which costs API calls and storage the free deployment avoids.
* **Gold labels are single files** chosen by the benchmark authors. A miss
  can be another reasonable file.
* **Benchmark expansions** were produced once by `openai/gpt-oss-120b` on Groq
  at temperature 0 and cached (`expansions_v1.json`). A different model or
  run will suggest different names.
* **Latency was not measured** under deployment conditions: the harness's
  timings mix caching effects across configurations. Change 4 adds one LLM
  round trip (capped at 8 s).
* **Only file retrieval is evaluated,** not the generated answers.

## Files

* `run_github_benchmark.py`: harness (configurations, stage attribution, report)
* `offline_github.py`: offline GitHub REST API over pinned checkouts
* `fetch_repos.py`, `repositories.json`, `queries_v1.json`: benchmark inputs
* `expansions_v1.json`, `expansions_anonymous_v1.json`: cached LLM expansions
* Code: `src/services/github/path_ranking.py`,
  `src/services/github/github_content.py` (switches),
  `backend/services/github_query_expansion.py`,
  `backend/services/github_settings.py`
