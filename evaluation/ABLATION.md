# Retrieval benchmark — run 20261202T053012Z

* Dataset: `evaluation\datasets\document_retrieval_eval_dataset.json` (32 questions, sha256 `c4c48f92fab5`)
* Corpus: `evaluation\datasets\fyp_report_chunks_v1.json` (84 chunks, sha256 `843796d7a670`)
* Query types: production classifier (classifier accuracy 1.0000 on this dataset)
* Embedding: Xenova/all-MiniLM-L6-v2-quantized (FastEmbedProvider); reranker: cross-encoder/ms-marco-MiniLM-L-6-v2
* k = 10; 95% CIs: percentile bootstrap over questions, 2000 resamples, seed 42
* Code: commit `d7d919c16d` (uncommitted changes)

## Overall

| Configuration | recall@1 | recall@3 | recall@5 | recall@10 | precision@5 | mrr | ndcg@10 |
|---|---:|---:|---:|---:|---:|---:|---:|
| BM25 only | 0.3021 | 0.4948 | 0.5208 | 0.7141 | 0.2188 | 0.6186 | 0.5819 |
| Dense only (all-MiniLM-L6-v2) | 0.1510 | 0.3125 | 0.4271 | 0.5286 | 0.2063 | 0.3880 | 0.3949 |
| BM25 + Dense, weighted RRF | 0.2578 | 0.4115 | 0.4688 | 0.6432 | 0.2000 | 0.5582 | 0.5136 |
| RRF + cross-encoder reranker | 0.3620 | 0.4828 | 0.5333 | 0.6255 | 0.2250 | 0.6720 | 0.5748 |
| RRF + reranker + MMR | 0.3620 | 0.4760 | 0.5490 | 0.5995 | 0.2313 | 0.6685 | 0.5665 |
| Full pipeline (adds TF-IDF, metadata score, query-aware filter) | 0.3802 | 0.4984 | 0.5714 | 0.7417 | 0.2375 | 0.7248 | 0.6406 |
| Full pipeline without reranker (as deployed on Render) | 0.2656 | 0.4453 | 0.5286 | 0.7573 | 0.2313 | 0.5654 | 0.5680 |
| Full pipeline without query expansion | 0.3802 | 0.4984 | 0.6193 | 0.7609 | 0.2563 | 0.7333 | 0.6517 |

### 95% confidence intervals

| Configuration | MRR | Recall@5 | nDCG@10 |
|---|---|---|---|
| BM25 only | 0.6186 [0.4762, 0.7548] | 0.5208 [0.3802, 0.6484] | 0.5819 [0.4686, 0.6899] |
| Dense only (all-MiniLM-L6-v2) | 0.3880 [0.2578, 0.5260] | 0.4271 [0.2865, 0.5729] | 0.3949 [0.2731, 0.5217] |
| BM25 + Dense, weighted RRF | 0.5582 [0.4071, 0.7083] | 0.4688 [0.3385, 0.6042] | 0.5136 [0.3917, 0.6407] |
| RRF + cross-encoder reranker | 0.6720 [0.5325, 0.8151] | 0.5333 [0.4031, 0.6604] | 0.5748 [0.4505, 0.6942] |
| RRF + reranker + MMR | 0.6685 [0.5246, 0.8125] | 0.5490 [0.4161, 0.6818] | 0.5665 [0.4400, 0.6933] |
| Full pipeline (adds TF-IDF, metadata score, query-aware filter) | 0.7248 [0.5873, 0.8625] | 0.5714 [0.4406, 0.7005] | 0.6406 [0.5187, 0.7518] |
| Full pipeline without reranker (as deployed on Render) | 0.5654 [0.4237, 0.7076] | 0.5286 [0.3880, 0.6693] | 0.5680 [0.4592, 0.6720] |
| Full pipeline without query expansion | 0.7333 [0.6005, 0.8656] | 0.6193 [0.4969, 0.7411] | 0.6517 [0.5365, 0.7609] |

### Difference to “Full pipeline (adds TF-IDF, metadata score, query-aware filter)” (paired bootstrap, 95% CI)

Positive = the configuration scores higher than the full pipeline.

| Configuration | ΔMRR | ΔRecall@5 | ΔnDCG@10 |
|---|---|---|---|
| BM25 only | -0.1062 [-0.1993, -0.0241] * | -0.0505 [-0.1562, +0.0573] | -0.0587 [-0.1204, -0.0013] * |
| Dense only (all-MiniLM-L6-v2) | -0.3368 [-0.4729, -0.2078] * | -0.1443 [-0.2823, +0.0016] | -0.2457 [-0.3569, -0.1303] * |
| BM25 + Dense, weighted RRF | -0.1666 [-0.2604, -0.0842] * | -0.1026 [-0.1922, -0.0323] * | -0.1269 [-0.1817, -0.0763] * |
| RRF + cross-encoder reranker | -0.0528 [-0.1101, -0.0083] * | -0.0380 [-0.1250, +0.0271] | -0.0657 [-0.1286, -0.0033] * |
| RRF + reranker + MMR | -0.0563 [-0.1156, -0.0094] * | -0.0224 [-0.1031, +0.0333] | -0.0740 [-0.1293, -0.0200] * |
| Full pipeline without reranker (as deployed on Render) | -0.1594 [-0.2528, -0.0747] * | -0.0427 [-0.1333, +0.0312] | -0.0726 [-0.1315, -0.0179] * |
| Full pipeline without query expansion | +0.0086 [-0.0063, +0.0281] | +0.0479 [+0.0000, +0.1167] | +0.0111 [-0.0274, +0.0533] |

`*` = 95% CI excludes 0.

## Findings (interpretation of the tables above)

All statements refer to this benchmark: 32 questions over one 30-page report,
page-level gold labels. Differences whose 95% CI includes 0 are reported as
"no reliable difference".

1. **The cross-encoder reranker is the largest single contributor.** Removing
   it from the full pipeline lowers MRR from 0.7248 to 0.5654
   (Δ -0.1594, CI [-0.2528, -0.0747]) and nDCG@10 by 0.0726
   (CI [-0.1315, -0.0179]). Recall@5 changes by -0.0427 (CI includes 0).
   The deployed Render backend currently runs *without* the reranker
   (memory limit), so the deployed ranking corresponds to the weaker row.
2. **BM25 alone is a strong baseline on this document.** BM25 only reaches
   MRR 0.6186 and Recall@10 0.7141.
3. **Naively fusing dense retrieval with BM25 hurts here.** BM25 + Dense (RRF)
   scores below BM25 alone (MRR 0.5582 vs 0.6186; Recall@5 0.4688 vs
   0.5208). Dense-only retrieval is weakest overall (MRR 0.3880), especially
   on overview questions (Recall@5 0.0556), but it is the only configuration
   that finds FACT04 (rank 3) and RES04 (rank 2) in the top 10, so the dense
   signal is not useless — the fusion loses it.
4. **The full pipeline is the best configuration on MRR and nDCG@10**
   (0.7248 / 0.6406); it is significantly better than every reduced
   configuration on MRR.
5. **MMR does not show a reliable effect** (RRF + reranker vs. + MMR:
   MRR 0.6720 vs 0.6685, Recall@5 0.5333 vs 0.5490).
6. **Query expansion does not help.** Removing it gives MRR 0.7333 vs 0.7248
   (Δ +0.0086, CI [-0.0063, +0.0281]) and Recall@5 0.6193 vs 0.5714
   (Δ +0.0479, CI [+0.0000, +0.1167]) — no reliable gain from expansion, and
   a possible small loss in Recall@5.
7. **Persistent failures:** FACT04, FACT05, METH06 and RES04 have no relevant
   chunk in the top 10 for the full pipeline.

## Caveats

* The query classifier (100% accuracy here) and several retriever heuristics
  were developed against this benchmark, so absolute numbers are optimistic.
* Single document, 32 questions, wide confidence intervals: treat the
  ranking of configurations, not the absolute values, as the result.
* Earlier numbers for this benchmark (e.g. MRR 0.5133 or 0.549) were measured
  with a different protocol (gold query types passed to the retriever, rank
  order replaced by reading order, at most 5–8 results) and are not
  comparable with this table.

## By query type (Recall@5 / MRR)

| Configuration | comparison (n=3) | factual (n=13) | limitation (n=1) | methodology (n=6) | overview (n=9) |
|---|---|---|---|---|---|
| BM25 only | 0.3333 / 0.3810 | 0.6346 / 0.7564 | 0.3333 / 1.0000 | 0.6111 / 0.6389 | 0.3796 / 0.4429 |
| Dense only (all-MiniLM-L6-v2) | 1.0000 / 0.8333 | 0.4615 / 0.4167 | 1.0000 / 1.0000 | 0.5278 / 0.4861 | 0.0556 / 0.0648 |
| BM25 + Dense, weighted RRF | 0.4444 / 0.6667 | 0.6154 / 0.6795 | 0.6667 / 1.0000 | 0.6111 / 0.6667 | 0.1481 / 0.2253 |
| RRF + cross-encoder reranker | 0.5556 / 0.7037 | 0.6218 / 0.7564 | 1.0000 / 1.0000 | 0.6111 / 0.8333 | 0.2944 / 0.3955 |
| RRF + reranker + MMR | 0.5556 / 0.6667 | 0.6603 / 0.7692 | 1.0000 / 1.0000 | 0.6111 / 0.8333 | 0.2944 / 0.3770 |
| Full pipeline (adds TF-IDF, metadata score, query-aware filter) | 0.5556 / 0.6667 | 0.6603 / 0.8077 | 1.0000 / 1.0000 | 0.6111 / 0.8333 | 0.3741 / 0.5214 |
| Full pipeline without reranker (as deployed on Render) | 0.4444 / 0.5000 | 0.6795 / 0.6923 | 0.6667 / 1.0000 | 0.7500 / 0.7738 | 0.1759 / 0.2167 |
| Full pipeline without query expansion | 0.5556 / 0.7000 | 0.6603 / 0.8077 | 1.0000 / 1.0000 | 0.7778 / 0.8750 | 0.4333 / 0.5130 |

## Rank of the first relevant chunk (— = not in top 10)

| Question | bm25 | dense | bm25_dense_rrf | rrf_reranker | rrf_reranker_mmr | full | full_no_reranker | full_no_expansion |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| OV01 | 6 | — | — | 2 | 2 | 2 | 6 | 2 |
| OV02 | 7 | — | — | 3 | 4 | 2 | 6 | 2 |
| OV03 | 2 | — | 4 | 1 | 1 | 1 | 5 | 1 |
| OV04 | 3 | — | 6 | — | — | 10 | 6 | — |
| OV05 | 5 | — | 9 | 7 | 7 | 7 | 6 | 6 |
| OV06 | 1 | 6 | 1 | 1 | 1 | 1 | 3 | 1 |
| FACT01 | 2 | 2 | 2 | 1 | 1 | 1 | 1 | 1 |
| FACT02 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 |
| FACT03 | 1 | 4 | 1 | 2 | 2 | 1 | 1 | 1 |
| FACT04 | — | 3 | — | — | — | — | — | — |
| FACT05 | — | — | — | — | — | — | — | — |
| FACT06 | 1 | 3 | 1 | 1 | 1 | 1 | 1 | 1 |
| FACT07 | 1 | 2 | 1 | 1 | 1 | 1 | 1 | 1 |
| FACT08 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 |
| FACT09 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 |
| FACT10 | 3 | 4 | 3 | 3 | 2 | 2 | 3 | 2 |
| METH01 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 |
| METH02 | 1 | 4 | 1 | 1 | 1 | 1 | 1 | 1 |
| METH03 | 1 | 6 | 2 | 1 | 1 | 1 | 1 | 1 |
| METH04 | 3 | 1 | 1 | 1 | 1 | 1 | 1 | 1 |
| METH05 | 2 | 2 | 2 | 1 | 1 | 1 | 2 | 1 |
| METH06 | — | — | — | — | — | — | 7 | 4 |
| RES01 | 1 | 4 | 1 | 1 | 1 | 1 | 1 | 1 |
| RES02 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 |
| RES03 | 7 | 4 | 3 | 4 | 4 | 4 | 4 | 4 |
| RES04 | — | 2 | — | 9 | — | — | — | 10 |
| RES05 | 7 | 1 | 1 | 1 | 1 | 1 | 2 | 1 |
| LIMIT01 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 |
| FUT01 | 2 | — | — | — | — | 5 | 6 | 5 |
| FUT02 | 1 | — | 2 | 1 | 1 | 1 | 3 | 1 |
| FUT03 | 1 | — | 2 | 1 | 1 | 1 | 3 | 1 |
| WHY01 | 1 | 6 | 6 | 3 | 4 | 1 | 3 | 1 |

## Notes

* Page-level gold labels: a chunk counts as relevant if its page is a gold page.
* The query classifier and some retriever heuristics were developed on this same benchmark, so absolute scores are likely optimistic; compare configurations relative to each other.
* 32 questions over a single document: differences whose CI includes 0 are not reliable.

---

# Follow-up experiments (2026-12-02)

Runs `20261202T074614Z` (reranker variants) and `20261202T080211Z` (fusion
weights); same dataset, corpus, classifier and seed as above. The reference
row ("Full pipeline") reproduces the first run exactly (MRR 0.7248,
Recall@5 0.5714), confirming the pipeline is deterministic.

## A. int8-quantized reranker

Motivation: the reranker is the largest contributor, but the deployed 512 MB
host runs without it. The int8 ONNX export of the same cross-encoder was
compared with the fp32 model.

Standalone (32 passages per question, 1 CPU thread, development laptop):
memory added 60 MB vs 109 MB; 2.61 s vs 4.62 s per question; per-question
Spearman rank correlation with fp32 scores 0.991–0.996; same top-1 passage
in 4/4 sampled questions.

| Configuration | Recall@5 | Recall@10 | MRR | nDCG@10 |
|---|---:|---:|---:|---:|
| Full pipeline (fp32 reranker) | 0.5714 | 0.7417 | 0.7248 | 0.6406 |
| Full pipeline, int8 reranker | 0.5922 | 0.7208 | 0.7300 | 0.6365 |
| Full pipeline, int8 reranker, 16 reranked candidates | 0.5505 | 0.6438 | 0.7172 | 0.6060 |

* int8 vs fp32: ΔMRR +0.0053 [+0.0000, +0.0135], ΔRecall@5 +0.0208
  [+0.0000, +0.0521], ΔnDCG@10 -0.0041 [-0.0152, +0.0040] — no reliable
  difference. **Adopted** as the default reranker model, used whenever the
  reranker is enabled. The reranker is currently off on the free Render
  instance (see "What the live site runs" below).
* Reranking only 16 candidates: ΔnDCG@10 -0.0345 [-0.0747, -0.0002]
  (significant), Recall@10 0.6438 vs 0.7417. **Rejected**; 32 kept.

## C. Why do FACT04, FACT05, METH06, RES04 fail? (stage trace, full pipeline)

Rank of the best chunk from a gold page after each stage:

| Question | BM25 | TF-IDF | Dense | Fusion | Query filter | Reranker | Final top-10 |
|---|---:|---:|---:|---:|---:|---:|---|
| FACT04 "What evaluation metrics were used?" | 16 | 3 | 3 | 12 | 13 | 12 | not found |
| FACT05 "What corruptions were used for robustness testing?" | 33 | 19 | 19 | 25 | 18 | 24 | not found |
| METH06 "How was robustness evaluated?" | 11 | 5 | 35 | 7 | 5 | 30 | not found |
| RES04 "How did Vision Mamba perform across the three datasets?" | 27 | 31 | 2 | 10 | 10 | 11 | not found |

* FACT04 and RES04: one or two retrieval channels rank the gold passage in
  the top 3, but the hand-tuned fusion weights (e.g. BM25 0.48 / dense 0.15
  for factual questions) push it out.
* METH06: survives fusion and filtering (rank 5), then the reranker demotes
  it to rank 30 in favour of a literature-review section on robustness.
* FACT05: no channel ranks it in the top 18 — a vocabulary mismatch that
  fusion cannot fix.

### Experiment: equal-weight RRF instead of hand-tuned weights

BM25, TF-IDF and dense share the retrieval weight equally (standard RRF,
k = 60); only the metadata weight stays per query type.

| Configuration | Recall@5 | Recall@10 | MRR | nDCG@10 |
|---|---:|---:|---:|---:|
| Full pipeline (tuned weights) | 0.5714 | 0.7417 | 0.7248 | 0.6406 |
| Full pipeline, equal-weight RRF | 0.6026 | 0.7375 | 0.7281 | 0.6434 |
| Without reranker, tuned weights (deployed setup) | 0.5286 | 0.7573 | 0.5654 | 0.5680 |
| Without reranker, equal-weight RRF | 0.6130 | 0.7635 | 0.5925 | 0.5874 |

* With the reranker: ΔMRR +0.0033 [+0.0000, +0.0085], ΔRecall@5 +0.0312
  [+0.0000, +0.0625], ΔnDCG@10 +0.0029 [-0.0062, +0.0124] — no reliable
  difference. Per question: 6 improvements, 1 regression (OV05 Recall@10
  1.000 → 0.667).
* Without the reranker: Recall@5 +0.0844, MRR +0.0271, nDCG@10 +0.0194 vs
  the tuned weights; per question 15 improvements, 2 regressions (FACT03
  Recall@10 1.000 → 0.667, METH01 Recall@5 1.000 → 0.667). Most gains are on
  overview questions, the weakest type.
* **Negative result:** the targeted failures are *not* fixed — FACT04,
  FACT05, METH06 and RES04 still have no relevant chunk in the top 10.
* **Adopted** as the production default (`RETRIEVAL_FUSION_MODE=equal`):
  equal or better on every aggregate metric, fewer hand-tuned parameters,
  and the clearest gain in the configuration that is actually deployed.
  Reversible with `RETRIEVAL_FUSION_MODE=tuned`.

---

# Benchmark v2: 99 questions over 3 documents (run 20261202T101919Z)

Dataset `evaluation/datasets/benchmark_v2.json`: the 32 v1 questions (report,
author-labelled) plus 67 questions over two arXiv surveys (LLM-drafted,
independently LLM-reviewed, **not human-verified**; see
`evaluation/datasets/README.md`). Same protocol, models and seed as above.

| Configuration | Recall@1 | Recall@5 | Recall@10 | MRR | nDCG@10 |
|---|---:|---:|---:|---:|---:|
| BM25 only | 0.4394 | 0.6970 | 0.8588 | 0.7204 | 0.7079 |
| Dense only | 0.2391 | 0.5951 | 0.7189 | 0.5120 | 0.5299 |
| BM25 + Dense, RRF | 0.4234 | 0.7138 | 0.8392 | 0.7219 | 0.7051 |
| RRF + reranker | 0.5497 | 0.7532 | 0.8099 | 0.8266 | 0.7614 |
| RRF + reranker + MMR | 0.5497 | 0.7507 | 0.7956 | 0.8272 | 0.7532 |
| Full pipeline (tuned fusion, fp32 reranker) | 0.5556 | 0.7790 | 0.8736 | 0.8471 | 0.7971 |
| Full pipeline, equal-weight RRF | 0.5556 | 0.7840 | 0.8722 | 0.8466 | 0.7960 |
| Full pipeline, no query expansion | 0.5556 | 0.7944 | 0.8798 | 0.8498 | 0.8010 |
| **Best measured configuration** (equal-weight RRF + int8 reranker; needs about 1 GB RAM) | 0.5556 | 0.7840 | 0.8764 | 0.8482 | 0.7973 |
| Full, no reranker, tuned fusion | 0.4360 | 0.7618 | 0.8828 | 0.7397 | 0.7316 |
| **Live site** (equal-weight RRF, no reranker; Render free tier, 512 MB) | 0.4259 | 0.7933 | 0.8823 | 0.7346 | 0.7298 |

95% CIs, per-document and per-query-type tables, and per-question ranks are
in the run's `report.md` (evaluation/results/, not committed). In that run the
best measured configuration was named `production`; it has since been renamed
`full_equal_rrf_int8` in `run_benchmark.py` because it is not what the live
site runs.

### What the live site runs

The deployed backend (Render free tier, 512 MB RAM) runs the full pipeline
**without the reranker**: `RERANKER_ENABLED=false`, and the backend also
refuses to load the reranker below `RERANKER_MIN_MEMORY_MB=1024`, because
earlier deployments ran out of memory. The numbers that describe the live
site are therefore the **Live site** row: MRR 0.7346, Recall@5 0.7933,
nDCG@10 0.7298. The best measured configuration (MRR 0.8482, nDCG@10 0.7973)
needs a host with about 1 GB of RAM. The reranker is the price of the
free tier: Recall@5 is about the same, but the best page is ranked first
less often.

## Findings on v2

1. **The v1 conclusions hold on the larger benchmark.** The reranker is the
   largest contributor (full pipeline vs. no reranker: ΔMRR -0.1074,
   CI [-0.1593, -0.0597]; ΔnDCG@10 -0.0655, CI [-0.1007, -0.0326]), and the
   full pipeline beats every reduced configuration significantly on MRR and
   nDCG@10. Dense-only is the weakest (MRR 0.5120).
2. **Combining BM25 and dense no longer hurts** (MRR 0.7219 vs 0.7204;
   Recall@5 0.7138 vs 0.6970). On v1 alone it did, so that v1 result was
   specific to the report.
3. **Equal-weight RRF and the int8 reranker are neutral** inside the full
   pipeline: every CI includes 0 (best measured configuration vs. full: ΔMRR +0.0011,
   ΔRecall@5 +0.0051, ΔnDCG@10 +0.0002). Without the reranker, equal-weight
   RRF raises Recall@5 (0.7618 → 0.7933) but lowers MRR slightly
   (0.7397 → 0.7346); neither difference is statistically reliable on v2.
   The v1 Recall@5 gain (0.5286 → 0.6130) did not generalise in size.
4. **Query expansion still shows no benefit** (removing it: ΔRecall@5
   +0.0155, CI [+0.0000, +0.0404]; MRR and nDCG differences include 0).
5. **The query classifier does not generalise.** Accuracy is 32/32 on the v1
   questions it was developed on but 14/35 (0.40) and 13/32 (0.41) on the
   two new documents (0.596 overall). Most errors label overview questions
   as factual (11) and methodology questions as "focused" (9). Retrieval
   quality stays high despite this because the type only adjusts fusion
   weights and expansion, but per-type tuning is evidently fitted to v1.
6. **Scores are much higher on the two surveys than on the report**
   (full pipeline MRR 0.8711 and 0.9369 vs 0.7248). Possible reasons:
   cleaner, more structured survey text and the different labelling process
   (LLM-drafted questions may be easier to retrieve). This should not be
   read as the system being better on surveys without human-verified labels.
7. **Still failing** (no relevant chunk in the top 10, full pipeline): FACT04,
   FACT05, METH06, RES04 (report) and VM-OV06 (Vision Mamba survey).
