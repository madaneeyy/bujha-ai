"""
Document-retrieval benchmark and ablation study.

One command evaluates one or more pipeline configurations on the same frozen
benchmark and writes Markdown + CSV results:

    python -m evaluation.run_benchmark                 # full ablation
    python -m evaluation.run_benchmark --config full   # one configuration
    python -m evaluation.run_benchmark --list          # show configurations

Outputs (evaluation/results/<run_id>/):
    report.md        overall and per-query-type tables, deltas with 95% CIs
    overall.csv      one row per configuration
    by_type.csv      one row per configuration x query type
    per_query.csv    first-relevant rank and metrics per question
    run.json         configuration, models, library versions, dataset hashes,
                     git commit, seed -> everything needed to reproduce

Methodology (see evaluation/retrieval_metrics.py for metric definitions):
* Corpus: frozen chunk file (evaluation/datasets/...), never re-chunked here.
* Query types come from the production classifier, not the gold labels
  (use --gold-query-type to evaluate with gold types instead).
* Rankings come from DocumentRetriever.retrieve_ranked: rank order is kept
  (no reading-order re-sort) and exactly k=10 results are returned.
* Dense retrieval uses the local embedding model (the benchmark chunks are
  not in the database, so pgvector is not involved).
* Everything is deterministic; the bootstrap uses a fixed seed.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import platform
import subprocess
import sys
import time
from collections import defaultdict
from datetime import datetime, timezone
from importlib import metadata as importlib_metadata
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# Benchmark chunks are not stored in Supabase: always use local dense scoring.
os.environ.setdefault("DENSE_RETRIEVAL_BACKEND", "local")
os.environ.setdefault("PGVECTOR_ENABLED", "false")

from evaluation.retrieval_metrics import (  # noqa: E402
    K_VALUES,
    bootstrap_ci,
    mean,
    paired_bootstrap_delta,
    question_metrics,
)

DATASET = ROOT / "evaluation" / "datasets" / "document_retrieval_eval_dataset.json"
CHUNKS = ROOT / "evaluation" / "datasets" / "fyp_report_chunks_v1.json"
RESULTS = ROOT / "evaluation" / "results"
SEED = 42
K = 10

_ALL_OFF = {key: False for key in (
    "bm25", "tfidf", "dense", "metadata", "query_filter", "reranker", "mmr",
)}

INT8_RERANKER = "cross-encoder/ms-marco-MiniLM-L-6-v2-int8"

# name -> (description, components[, retriever options]). Query expansion and
# query classification are shared by every configuration unless stated
# otherwise. Retriever options (e.g. reranker model) create a separate
# DocumentRetriever for that configuration.
CONFIGS: Dict[str, tuple] = {
    "bm25": ("BM25 only", {**_ALL_OFF, "bm25": True}),
    "dense": ("Dense only (all-MiniLM-L6-v2)", {**_ALL_OFF, "dense": True}),
    "bm25_dense_rrf": ("BM25 + Dense, weighted RRF", {**_ALL_OFF, "bm25": True, "dense": True}),
    "rrf_reranker": ("RRF + cross-encoder reranker",
                     {**_ALL_OFF, "bm25": True, "dense": True, "reranker": True}),
    "rrf_reranker_mmr": ("RRF + reranker + MMR",
                         {**_ALL_OFF, "bm25": True, "dense": True, "reranker": True, "mmr": True}),
    "full": ("Full pipeline (adds TF-IDF, metadata score, query-aware filter)", {}),
    "full_no_reranker": ("Full pipeline without reranker (as deployed on Render)", {"reranker": False}),
    "full_no_expansion": ("Full pipeline without query expansion", {"query_expansion": False}),
    "full_int8_reranker": ("Full pipeline, int8-quantized reranker", {},
                           {"reranker_model_name": INT8_RERANKER}),
    "full_int8_reranker_16": ("Full pipeline, int8 reranker, 16 reranked candidates", {},
                              {"reranker_model_name": INT8_RERANKER, "reranker_candidate_count": 16}),
    "full_equal_rrf": ("Full pipeline, equal-weight RRF (no tuned channel weights)", {},
                       {"fusion_mode": "equal"}),
    "full_equal_rrf_no_reranker": ("Live site: equal-weight RRF, no reranker (Render free tier, 512 MB)",
                                   {"reranker": False}, {"fusion_mode": "equal"}),
    "full_equal_rrf_int8": ("Best measured: equal-weight RRF + int8 reranker (needs ~1 GB RAM)", {},
                   {"fusion_mode": "equal", "reranker_model_name": INT8_RERANKER}),
}
ABLATION_ORDER = list(CONFIGS)
REFERENCE = "full"

SUMMARY_METRICS = ["recall@1", "recall@3", "recall@5", "recall@10", "precision@5", "mrr", "ndcg@10"]


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _git_commit() -> Dict[str, Any]:
    def run(*args: str) -> str:
        return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    try:
        return {"commit": run("rev-parse", "HEAD"), "dirty": bool(run("status", "--porcelain"))}
    except OSError:
        return {"commit": None, "dirty": None}


def _versions() -> Dict[str, str]:
    versions = {"python": platform.python_version()}
    for package in ("fastembed", "onnxruntime", "scikit-learn", "numpy", "sentence-transformers"):
        try:
            versions[package] = importlib_metadata.version(package)
        except importlib_metadata.PackageNotFoundError:
            pass
    return versions


def _load(dataset_path: Path, include_drafts: bool):
    """Questions, corpora and dataset metadata.

    Each question may name its corpus file ("document"); questions without
    one use the original single-document corpus. Questions whose "status" is
    not "verified" (e.g. "draft") are skipped unless include_drafts is set,
    so unreviewed gold labels never reach reported numbers.
    """
    dataset = json.loads(dataset_path.read_text(encoding="utf-8"))
    questions = []
    skipped = 0
    for q in dataset["questions"]:
        status = q.get("status", "verified")
        if status == "verified" or (include_drafts and status == "draft"):
            questions.append({**q, "document": q.get("document", CHUNKS.name)})
        else:
            skipped += 1
    corpora: Dict[str, List[Dict[str, Any]]] = {}
    for name in sorted({q["document"] for q in questions}):
        corpora[name] = json.loads((CHUNKS.parent / name).read_text(encoding="utf-8"))["chunks"]
    return questions, corpora, dataset, skipped


def _classifier_accuracy(retriever, questions) -> float:
    correct = sum(
        1 for q in questions if retriever._query_type(q["question"]) == q["query_type"]
    )
    return correct / len(questions)


def evaluate(config_names: List[str], gold_query_type: bool,
             dataset_path: Path = DATASET, include_drafts: bool = False) -> Path:
    from src.services.document_rag.document_retriever import DocumentRetriever
    from src.services.github_rag.embedding_provider import (
        RERANKER_MODEL_NAME,
        create_embedding_provider,
    )

    questions, corpora, dataset, skipped = _load(dataset_path, include_drafts)
    if not questions:
        raise SystemExit("No verified questions to evaluate (use --include-drafts to test drafts).")
    retriever = DocumentRetriever(reranker_enabled=True)
    retrievers: Dict[str, Any] = {}

    def retriever_for(name: str):
        options = CONFIGS[name][2] if len(CONFIGS[name]) > 2 else {}
        if not options:
            return retriever
        key = json.dumps(options, sort_keys=True)
        if key not in retrievers:
            retrievers[key] = DocumentRetriever(reranker_enabled=True, **options)
        return retrievers[key]

    per_query: Dict[str, List[Dict[str, Any]]] = {}
    timings: Dict[str, float] = {}
    for name in config_names:
        description, components = CONFIGS[name][0], CONFIGS[name][1]
        config_retriever = retriever_for(name)
        rows = []
        start = time.perf_counter()
        for q in questions:
            ranked = config_retriever.retrieve_ranked(
                q["question"], corpora[q["document"]],
                query_type=q["query_type"] if gold_query_type else None,
                k=K, components=components,
            )
            metrics = question_metrics(ranked, q["gold_pages"])
            rows.append({
                "config": name,
                "id": q["id"],
                "document": q["document"],
                "query_type": q["query_type"],
                "predicted_type": retriever._query_type(q["question"]),
                "retrieved_pages": [c.get("page") for c in ranked],
                **metrics,
            })
        timings[name] = time.perf_counter() - start
        per_query[name] = rows
        print(f"  {name:20s} MRR {mean([r['mrr'] for r in rows]):.4f}  "
              f"R@5 {mean([r['recall@5'] for r in rows]):.4f}  ({timings[name]:.1f}s)", flush=True)

    provider = create_embedding_provider()
    run = {
        "run_id": datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ"),
        "dataset": {"path": str(dataset_path.relative_to(ROOT)), "sha256": _sha256(dataset_path),
                    "questions": len(questions), "skipped_unverified": skipped,
                    "includes_drafts": include_drafts, "name": dataset.get("name")},
        "corpora": [{"path": str((CHUNKS.parent / name).relative_to(ROOT)),
                     "sha256": _sha256(CHUNKS.parent / name), "chunks": len(chunks),
                     "questions": sum(1 for q in questions if q["document"] == name)}
                    for name, chunks in corpora.items()],
        "query_types": "gold labels" if gold_query_type else "production classifier",
        "classifier_accuracy": _classifier_accuracy(retriever, questions),
        "k": K,
        "seed": SEED,
        "bootstrap_iterations": 2000,
        "models": {
            "embedding": getattr(provider, "MODEL_NAME", type(provider).__name__),
            "embedding_provider": type(provider).__name__,
            "reranker": RERANKER_MODEL_NAME,
        },
        "retriever": {
            "candidate_multiplier": retriever.candidate_multiplier,
            "mmr_lambda": retriever.mmr_lambda,
            "reranker_candidate_count": retriever.reranker_candidate_count,
            "rrf_k": 60,
        },
        "configs": {name: {"description": CONFIGS[name][0],
                           "components": {**retriever.DEFAULT_COMPONENTS, **CONFIGS[name][1]},
                           "retriever_options": CONFIGS[name][2] if len(CONFIGS[name]) > 2 else {},
                           "seconds": round(timings[name], 2)} for name in config_names},
        "git": _git_commit(),
        "versions": _versions(),
        "platform": platform.platform(),
    }

    out = RESULTS / run["run_id"]
    out.mkdir(parents=True, exist_ok=True)
    (out / "run.json").write_text(json.dumps(run, indent=2), encoding="utf-8")
    _write_csvs(out, per_query, config_names)
    (out / "report.md").write_text(_report(run, per_query, config_names), encoding="utf-8")
    return out


def _write_csvs(out: Path, per_query, config_names) -> None:
    metric_names = ["mrr"] + [f"{m}@{k}" for k in K_VALUES for m in ("recall", "precision", "ndcg", "hit")]

    with open(out / "per_query.csv", "w", newline="", encoding="utf-8") as handle:
        fields = ["config", "id", "document", "query_type", "predicted_type", "first_relevant_rank",
                  "retrieved_pages"] + metric_names
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for name in config_names:
            for row in per_query[name]:
                writer.writerow({**row, "retrieved_pages": " ".join(map(str, row["retrieved_pages"]))})

    with open(out / "overall.csv", "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["config", "questions"] + metric_names)
        for name in config_names:
            rows = per_query[name]
            writer.writerow([name, len(rows)] + [round(mean([r[m] for r in rows]), 4) for m in metric_names])

    with open(out / "by_type.csv", "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["config", "query_type", "questions"] + metric_names)
        for name in config_names:
            groups = defaultdict(list)
            for row in per_query[name]:
                groups[row["query_type"]].append(row)
            for query_type in sorted(groups):
                rows = groups[query_type]
                writer.writerow([name, query_type, len(rows)]
                                + [round(mean([r[m] for r in rows]), 4) for m in metric_names])


def _fmt(value: float) -> str:
    return f"{value:.4f}"


def _report(run, per_query, config_names) -> str:
    lines = [
        f"# Retrieval benchmark — run {run['run_id']}",
        "",
        f"* Dataset: `{run['dataset']['path']}` ({run['dataset']['questions']} questions, "
        f"sha256 `{run['dataset']['sha256'][:12]}`; "
        f"{run['dataset']['skipped_unverified']} unverified questions skipped)"
        + (" — **INCLUDES UNVERIFIED DRAFT QUESTIONS; not for reporting**"
           if run['dataset']['includes_drafts'] else ""),
        *[f"* Corpus: `{c['path']}` ({c['chunks']} chunks, {c['questions']} questions, "
          f"sha256 `{c['sha256'][:12]}`)" for c in run["corpora"]],
        f"* Query types: {run['query_types']} (classifier accuracy "
        f"{run['classifier_accuracy']:.4f} on this dataset)",
        f"* Embedding: {run['models']['embedding']} ({run['models']['embedding_provider']}); "
        f"reranker: {run['models']['reranker']}",
        f"* k = {run['k']}; 95% CIs: percentile bootstrap over questions, "
        f"{run['bootstrap_iterations']} resamples, seed {run['seed']}",
        f"* Code: commit `{(run['git']['commit'] or 'unknown')[:10]}`"
        f"{' (uncommitted changes)' if run['git']['dirty'] else ''}",
        "",
        "## Overall",
        "",
        "| Configuration | " + " | ".join(SUMMARY_METRICS) + " |",
        "|---|" + "---:|" * len(SUMMARY_METRICS),
    ]
    for name in config_names:
        rows = per_query[name]
        cells = [_fmt(mean([r[m] for r in rows])) for m in SUMMARY_METRICS]
        lines.append(f"| {CONFIGS[name][0]} | " + " | ".join(cells) + " |")

    lines += ["", "### 95% confidence intervals", "",
              "| Configuration | MRR | Recall@5 | nDCG@10 |", "|---|---|---|---|"]
    for name in config_names:
        rows = per_query[name]
        cells = []
        for metric in ("mrr", "recall@5", "ndcg@10"):
            values = [r[metric] for r in rows]
            low, high = bootstrap_ci(values, seed=run["seed"])
            cells.append(f"{_fmt(mean(values))} [{_fmt(low)}, {_fmt(high)}]")
        lines.append(f"| {CONFIGS[name][0]} | " + " | ".join(cells) + " |")

    if REFERENCE in per_query and len(config_names) > 1:
        lines += ["", f"### Difference to “{CONFIGS[REFERENCE][0]}” (paired bootstrap, 95% CI)", "",
                  "Positive = the configuration scores higher than the full pipeline.", "",
                  "| Configuration | ΔMRR | ΔRecall@5 | ΔnDCG@10 |", "|---|---|---|---|"]
        reference = per_query[REFERENCE]
        for name in config_names:
            if name == REFERENCE:
                continue
            cells = []
            for metric in ("mrr", "recall@5", "ndcg@10"):
                delta, low, high = paired_bootstrap_delta(
                    [r[metric] for r in per_query[name]], [r[metric] for r in reference], seed=run["seed"])
                marker = "" if low <= 0 <= high else " *"
                cells.append(f"{delta:+.4f} [{low:+.4f}, {high:+.4f}]{marker}")
            lines.append(f"| {CONFIGS[name][0]} | " + " | ".join(cells) + " |")
        lines += ["", "`*` = 95% CI excludes 0."]

    documents = sorted({r["document"] for r in per_query[config_names[0]]})
    if len(documents) > 1:
        lines += ["", "## By document (Recall@5 / MRR / nDCG@10)", ""]
        doc_counts = defaultdict(int)
        for r in per_query[config_names[0]]:
            doc_counts[r["document"]] += 1
        lines.append("| Configuration | " + " | ".join(
            f"{d.replace('_chunks_v1.json', '')} (n={doc_counts[d]})" for d in documents) + " |")
        lines.append("|---|" + "---|" * len(documents))
        for name in config_names:
            cells = []
            for d in documents:
                rows = [r for r in per_query[name] if r["document"] == d]
                cells.append(f"{_fmt(mean([r['recall@5'] for r in rows]))} / "
                             f"{_fmt(mean([r['mrr'] for r in rows]))} / "
                             f"{_fmt(mean([r['ndcg@10'] for r in rows]))}")
            lines.append(f"| {CONFIGS[name][0]} | " + " | ".join(cells) + " |")

    lines += ["", "## By query type (Recall@5 / MRR)", ""]
    types = sorted({r["query_type"] for r in per_query[config_names[0]]})
    counts = defaultdict(int)
    for r in per_query[config_names[0]]:
        counts[r["query_type"]] += 1
    lines.append("| Configuration | " + " | ".join(f"{t} (n={counts[t]})" for t in types) + " |")
    lines.append("|---|" + "---|" * len(types))
    for name in config_names:
        cells = []
        for t in types:
            rows = [r for r in per_query[name] if r["query_type"] == t]
            cells.append(f"{_fmt(mean([r['recall@5'] for r in rows]))} / {_fmt(mean([r['mrr'] for r in rows]))}")
        lines.append(f"| {CONFIGS[name][0]} | " + " | ".join(cells) + " |")

    lines += ["", "## Rank of the first relevant chunk (— = not in top 10)", ""]
    ids = [r["id"] for r in per_query[config_names[0]]]
    short = {name: name for name in config_names}
    lines.append("| Question | " + " | ".join(short[n] for n in config_names) + " |")
    lines.append("|---|" + "---:|" * len(config_names))
    for index, qid in enumerate(ids):
        cells = []
        for name in config_names:
            rank = per_query[name][index]["first_relevant_rank"]
            cells.append(str(rank) if rank else "—")
        lines.append(f"| {qid} | " + " | ".join(cells) + " |")

    lines += ["", "## Notes", "",
              "* Page-level gold labels: a chunk counts as relevant if its page is a gold page.",
              "* The query classifier and some retriever heuristics were developed on this same "
              "benchmark, so absolute scores are likely optimistic; compare configurations "
              "relative to each other.",
              "* 32 questions over a single document: differences whose CI includes 0 are not "
              "reliable."]
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", action="append", choices=list(CONFIGS),
                        help="configuration(s) to run (default: the full ablation)")
    parser.add_argument("--gold-query-type", action="store_true",
                        help="pass gold query types instead of the classifier's predictions")
    parser.add_argument("--list", action="store_true", help="list configurations and exit")
    parser.add_argument("--dataset", type=Path, default=DATASET,
                        help="benchmark JSON (default: the original 32-question dataset)")
    parser.add_argument("--include-drafts", action="store_true",
                        help="also evaluate questions with status 'draft' (testing only)")
    args = parser.parse_args()

    if args.list:
        for name in ABLATION_ORDER:
            print(f"{name:20s} {CONFIGS[name][0]}")
        return

    names = args.config or ABLATION_ORDER
    if REFERENCE not in names and len(names) > 1:
        names = names + [REFERENCE]
    dataset_path = args.dataset if args.dataset.is_absolute() else (ROOT / args.dataset)
    print(f"Running {len(names)} configuration(s) on {dataset_path.name} ...")
    out = evaluate(names, args.gold_query_type, dataset_path.resolve(), args.include_drafts)
    print(f"\nResults: {out.relative_to(ROOT)}")
    print((out / "report.md").read_text(encoding="utf-8").split("## By query type")[0])


if __name__ == "__main__":
    main()
