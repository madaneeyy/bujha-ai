"""
GitHub repository retrieval benchmark for the production pipeline.

Runs the exact code path of POST /ask for a GitHub question:

    build_github_documents()           file selection + fetching (GitHubContentService)
    get_document_chunker().chunk_documents()
    get_hybrid_retriever().retrieve(top_k=5)

over 200 locked queries on 20 repositories pinned at fixed commits. The
GitHub API is served offline from the pinned checkouts (offline_github.py),
so a run never depends on the live API, rate limits or repository drift.

Gold labels are file paths. Metrics are file-level: chunks of the same file
collapse into one result at the rank of its first chunk.

  * acquisition@files: share of gold files among the files the selector
    fetched (an upper bound for everything downstream);
  * hit@5 / recall@5 / MRR over the files in the final top-5 chunks.

Split (fixed before any result was seen): odd-numbered repositories are the
development split used to choose changes; even-numbered repositories are
held out and only used to confirm a change chosen on dev.

    python -m evaluation.github_benchmark.run_github_benchmark \
        --repos-dir evaluation/github_benchmark/repos --config production
"""

from __future__ import annotations

import argparse
import contextlib
import copy
import hashlib
import io
import json
import os
import statistics
import sys
import time
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, Iterator, List, Optional

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

os.environ["PGVECTOR_ENABLED"] = "false"
os.environ["DENSE_RETRIEVAL_BACKEND"] = "local"
os.environ.setdefault("OLLAMA_TEMPERATURE", "0")  # also used as the Groq temperature

from evaluation.github_benchmark.offline_github import LocalRepository, OfflineGitHub, install  # noqa: E402
from evaluation.retrieval_metrics import bootstrap_ci, mean, paired_bootstrap_delta  # noqa: E402

HERE = Path(__file__).resolve().parent
QUERIES = HERE / "queries_v1.json"
REPOSITORIES = HERE / "repositories.json"
RESULTS_DIR = ROOT / "evaluation" / "results"
TOP_K = 5  # production default (RAG_TOP_K)
SEED = 42
METRICS = ["acquisition", "hit@5", "recall@5", "mrr"]


def split_of(repository_id: str) -> str:
    return "dev" if int(repository_id[1:]) % 2 == 1 else "test"


# ---------------------------------------------------------------------------
# Configurations
# ---------------------------------------------------------------------------
# Every configuration is defined relative to LEGACY, the pipeline as it was
# before this benchmark (all new switches off, relevance filter on), so that a
# configuration means the same thing whatever backend/main.py defaults to.
# The one exception is "production", which runs the objects exactly as
# backend/main.py builds them from the environment.
#   service:   GitHubContentService class attributes (on top of LEGACY_SERVICE)
#   retriever: HybridRetriever attributes (on top of LEGACY_RETRIEVER)
#   chunker:   DocumentChunker attributes
#   patch:     optional callable(main_module) -> undo callable
# LLM query expansion always goes through the committed cache
# (expansions_v1.json), never a live uncached call.

LEGACY_SERVICE = {"PATH_RANKING": "lexical", "PREFER_PRIMARY_FILES": False, "CONTENT_RANKING": "legacy",
                  "SIZE_PRIOR_WEIGHT": 0.0, "QUERY_EXPANSION": False, "MAX_CANDIDATE_FILES": 24}
LEGACY_RETRIEVER = {"relevance_filter_enabled": True, "minimum_results": 1}

FILL_TOP_K = {"relevance_filter_enabled": False, "minimum_results": TOP_K}
BEST = {"PATH_RANKING": "fused", "PREFER_PRIMARY_FILES": True}
EXPANSIONS = HERE / "expansions_v1.json"
EXPANSIONS_ANON = HERE / "expansions_anonymous_v1.json"


def _cached_expander(cache_file: Path = EXPANSIONS, anonymous: bool = False) -> Callable[..., List[str]]:
    """LLM query expander with a committed on-disk cache keyed by
    (repository, question). Each query is sent to the LLM once; reruns and
    other configurations reuse the same expansion. Failures are retried and
    never cached, so an API error cannot silently become "no expansion"."""
    from backend.services import github_query_expansion as gqe
    from backend.services import llm_service

    cache: Dict[str, Any] = json.loads(cache_file.read_text(encoding="utf-8")) if cache_file.exists() else {}

    def expander(*, question: str, repository: str, description: str, layout: List[str]) -> List[str]:
        key = f"{repository}::{question}"
        if key in cache:
            return cache[key]["terms"]
        if anonymous:  # control: repository identity withheld, layout kept
            repository, description = "(name withheld)", ""
        prompt = gqe.PROMPT.format(repository=repository, description=description or "not provided",
                                   layout="\n".join(layout) or "(unknown)", question=question)
        last_error: Optional[Exception] = None
        for attempt in range(6):
            try:
                response = llm_service.chat(messages=[{"role": "user", "content": prompt}], stream=False)
                text = llm_service.extract_content(response)
                terms = gqe._parse_terms(text)[:10]
                if not terms:
                    raise ValueError(f"no terms parsed from reply: {text[:200]!r}")
                cache[key] = {"terms": terms, "model": llm_service.get_model(),
                              "layout_entries": len(layout)}
                cache_file.write_text(json.dumps(cache, indent=1, ensure_ascii=False, sort_keys=True),
                                      encoding="utf-8")
                return terms
            except Exception as exc:  # rate limits, timeouts, parse failures
                last_error = exc
                time.sleep(min(60, 5 * 2 ** attempt))
        raise RuntimeError(f"query expansion failed for {key}: {last_error}")

    return expander


def _install_expander(main: Any, anonymous: bool = False) -> Callable[[], None]:
    from src.services.github.github_content import GitHubContentService

    previous = GitHubContentService.__dict__.get("query_expander")
    GitHubContentService.query_expander = staticmethod(
        _cached_expander(EXPANSIONS_ANON if anonymous else EXPANSIONS, anonymous=anonymous))

    def undo() -> None:
        GitHubContentService.query_expander = previous

    return undo


CONFIGS: Dict[str, Dict[str, Any]] = {
    "legacy": {"description": "Pipeline before this benchmark (called 'production' in runs before 2026-12-03)"},
    "production": {"description": "As deployed: backend/main.py with its environment defaults",
                   "as_deployed": True},
    "path_fused": {"description": "Path ranking: legacy + stemmed path BM25 (RRF)",
                   "service": {"PATH_RANKING": "fused"}},
    "prefer_primary": {"description": "Prefer primary source over tests/examples/docs unless asked",
                       "service": {"PREFER_PRIMARY_FILES": True}},
    "fill_top_k": {"description": "Retriever returns top_k chunks (semantic relevance filter off)",
                   "retriever": FILL_TOP_K},
    "path_fused_primary": {"description": "path_fused + prefer_primary",
                           "service": {"PATH_RANKING": "fused", "PREFER_PRIMARY_FILES": True}},
    "all_three": {"description": "path_fused + prefer_primary + fill_top_k",
                  "service": {"PATH_RANKING": "fused", "PREFER_PRIMARY_FILES": True},
                  "retriever": FILL_TOP_K},
    "all_three_content": {"description": "all_three + fused content-stage ranking",
                          "service": {"PATH_RANKING": "fused", "PREFER_PRIMARY_FILES": True,
                                      "CONTENT_RANKING": "fused"},
                          "retriever": FILL_TOP_K},
    "content_fused": {"description": "Fused content-stage ranking only",
                      "service": {"CONTENT_RANKING": "fused"}},
    # Round 2: options A (size prior), B (bigger candidate pool), C (LLM expansion), on top of all_three.
    "best_size05": {"description": "all_three + size prior (weight 0.5)",
                    "service": {**BEST, "SIZE_PRIOR_WEIGHT": 0.5}, "retriever": FILL_TOP_K},
    "best_size1": {"description": "all_three + size prior (weight 1.0)",
                   "service": {**BEST, "SIZE_PRIOR_WEIGHT": 1.0}, "retriever": FILL_TOP_K},
    "best_pool40": {"description": "all_three + 40 path candidates instead of 24 (+16 API calls)",
                    "service": {**BEST, "MAX_CANDIDATE_FILES": 40}, "retriever": FILL_TOP_K},
    "best_llm": {"description": "all_three + LLM query expansion for file selection",
                 "service": {**BEST, "QUERY_EXPANSION": True}, "retriever": FILL_TOP_K,
                 "patch": _install_expander},
    "best_llm_anonymous": {"description": "Control: best_llm with repository name/description withheld",
                           "service": {**BEST, "QUERY_EXPANSION": True}, "retriever": FILL_TOP_K,
                           "patch": lambda main: _install_expander(main, anonymous=True)},
}


@contextlib.contextmanager
def applied(config: Dict[str, Any], main: Any) -> Iterator[Dict[str, Any]]:
    from src.services.github.github_content import GitHubContentService

    deployed = bool(config.get("as_deployed"))
    service = {} if deployed else {**LEGACY_SERVICE, **config.get("service", {})}
    retriever_attrs = {} if deployed else {**LEGACY_RETRIEVER, **config.get("retriever", {})}

    saved = {name: getattr(GitHubContentService, name) for name in service}
    saved_expander = GitHubContentService.__dict__.get("query_expander")
    for name, value in service.items():
        setattr(GitHubContentService, name, value)
    GitHubContentService.query_expander = staticmethod(_cached_expander())

    retriever = main.get_hybrid_retriever()
    chunker = main.get_document_chunker()
    if retriever_attrs:
        retriever = copy.copy(retriever)
        for name, value in retriever_attrs.items():
            if not hasattr(retriever, name):
                raise AttributeError(f"HybridRetriever has no attribute {name!r}")
            setattr(retriever, name, value)
    if config.get("chunker"):
        chunker = copy.copy(chunker)
        for name, value in config["chunker"].items():
            if not hasattr(chunker, name):
                raise AttributeError(f"DocumentChunker has no attribute {name!r}")
            setattr(chunker, name, value)

    undo: Optional[Callable[[], None]] = config["patch"](main) if config.get("patch") else None
    try:
        yield {"retriever": retriever, "chunker": chunker}
    finally:
        if undo:
            undo()
        for name, value in saved.items():
            setattr(GitHubContentService, name, value)
        GitHubContentService.query_expander = saved_expander


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------


def norm(path: str) -> str:
    value = str(path or "").replace("\\", "/").strip("/")
    while value.startswith("./"):
        value = value[2:]
    return value


def unique_files(paths: List[str]) -> List[str]:
    seen, ordered = set(), []
    for path in paths:
        p = norm(path)
        if p and p not in seen:
            seen.add(p)
            ordered.append(p)
    return ordered


def file_metrics(fetched: List[str], ranked: List[str], gold: List[str]) -> Dict[str, Any]:
    gold_set = {norm(g) for g in gold}
    top = ranked[:TOP_K]
    first = next((i + 1 for i, p in enumerate(top) if p in gold_set), None)
    return {
        "acquisition": len(gold_set & set(fetched)) / len(gold_set),
        "hit@5": 1.0 if first else 0.0,
        "recall@5": len(gold_set & set(top)) / len(gold_set),
        "mrr": 1.0 / first if first else 0.0,
        "first_gold_rank": first,
    }


def failure_stage(row: Dict[str, Any]) -> str:
    if row.get("error"):
        return "error"
    if row["hit@5"]:
        return "hit"
    if row["acquisition"] > 0:
        return "ranking (gold fetched, not in top 5)"
    if row.get("path_stage_recall", 0) > 0:
        return "content selection (gold path-ranked, not fetched)"
    return "path selection (gold not among path candidates)"


# ---------------------------------------------------------------------------
# Run
# ---------------------------------------------------------------------------


def load_repositories(repo_dirs: List[Path]) -> OfflineGitHub:
    lock = json.loads(REPOSITORIES.read_text(encoding="utf-8"))["repositories"]
    offline = OfflineGitHub()
    for rid, meta in lock.items():
        candidates = [d / meta["name"] for d in repo_dirs if (d / meta["name"]).is_dir()]
        if not candidates:
            raise SystemExit(f"{rid} {meta['repository']}: no checkout named {meta['name']!r} in {repo_dirs}. "
                             "Run fetch_repos.py first.")
        offline.add(LocalRepository(candidates[0], meta["commit"], meta))
    return offline


@contextlib.contextmanager
def recording_path_candidates() -> Iterator[List[List[str]]]:
    """Observe (not change) the path-ranking stage: every call to
    select_relevant_source_files appends the candidate paths it returned."""
    from src.services.github.github_content import GitHubContentService

    original = GitHubContentService.__dict__["select_relevant_source_files"]
    calls: List[List[str]] = []

    def wrapper(cls, *args: Any, **kwargs: Any):
        result = original.__func__(cls, *args, **kwargs)
        calls.append([str(c.get("path")) for c in result])
        return result

    GitHubContentService.select_relevant_source_files = classmethod(wrapper)
    try:
        yield calls
    finally:
        GitHubContentService.select_relevant_source_files = original


def run_config(name: str, queries: List[Dict[str, Any]], main: Any, quiet: bool) -> List[Dict[str, Any]]:
    config = CONFIGS[name]
    lock = json.loads(REPOSITORIES.read_text(encoding="utf-8"))["repositories"]
    rows = []
    with applied(config, main) as objects, recording_path_candidates() as path_calls:
        for index, q in enumerate(queries, 1):
            url = f"https://github.com/{lock[q['repository_id']]['repository']}"
            row: Dict[str, Any] = {
                "query_id": q["query_id"], "repository_id": q["repository_id"], "split": split_of(q["repository_id"]),
                "query_type": q.get("query_type") or "unlabelled", "difficulty": q.get("difficulty"),
                "gold_paths": q["gold_paths"],
            }
            started = time.perf_counter()
            path_calls.clear()
            try:
                sink = io.StringIO() if quiet else sys.stdout
                with contextlib.redirect_stdout(sink):
                    docs = main.build_github_documents(github_url=url, question=q["query"], branch=None)
                    documents = [{**d, "source": "github", "source_type": "github_repository", "github_url": url}
                                 for d in docs]
                    t_fetch = time.perf_counter()
                    chunks = objects["chunker"].chunk_documents(documents)
                    retrieved = objects["retriever"].retrieve(
                        question=q["query"], chunks=chunks, top_k=min(TOP_K, len(chunks))
                    )
                fetched = unique_files([d.get("path") for d in documents])
                ranked = unique_files([c.get("path") for c in retrieved])
                row.update(file_metrics(fetched, ranked, q["gold_paths"]))
                path_candidates = unique_files([p for call in path_calls for p in call])
                gold_set = {norm(g) for g in q["gold_paths"]}
                row.update({
                    "path_candidates": path_candidates,
                    "path_stage_recall": len(gold_set & set(path_candidates)) / len(gold_set),
                    "overview_mode": not path_calls,
                    "fetched_files": fetched, "ranked_files": ranked, "chunks": len(chunks), "returned_chunks": len(retrieved),
                    "selection_ms": round((t_fetch - started) * 1000, 1),
                    "total_ms": round((time.perf_counter() - started) * 1000, 1),
                })
            except Exception as exc:  # a failing query counts as a miss, never silently dropped
                row.update({m: 0.0 for m in METRICS})
                row.update({"first_gold_rank": None, "fetched_files": [], "ranked_files": [],
                            "path_candidates": [], "path_stage_recall": 0.0,
                            "error": f"{type(exc).__name__}: {exc}"})
            row["stage"] = failure_stage(row)
            rows.append(row)
            if index % 20 == 0 or index == len(queries):
                hits = sum(r["hit@5"] for r in rows)
                print(f"  [{name}] {index}/{len(queries)}  hit@5 so far {hits / len(rows):.3f}", flush=True)
    return rows


def summarise(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    out: Dict[str, Any] = {"n": len(rows)}
    for metric in METRICS:
        values = [r[metric] for r in rows]
        low, high = bootstrap_ci(values, seed=SEED)
        out[metric] = {"mean": round(mean(values), 4), "ci95": [round(low, 4), round(high, 4)]}
    out["stages"] = dict(Counter(r["stage"] for r in rows))
    returned = [r["returned_chunks"] for r in rows if "returned_chunks" in r]
    if returned:
        out["mean_returned_chunks"] = round(mean(returned), 2)
    fetched = [len(r["fetched_files"]) for r in rows]
    out["mean_fetched_files"] = round(mean(fetched), 2) if fetched else 0.0
    times = [r["total_ms"] for r in rows if "total_ms" in r]
    if times:
        out["median_ms"] = round(statistics.median(times), 1)
    return out


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_report(out_dir: Path, results: Dict[str, List[Dict[str, Any]]], baseline: str) -> str:
    lines = ["# GitHub retrieval benchmark", ""]
    lines.append(f"* Queries: {QUERIES.name} (sha256 {sha256(QUERIES)[:16]}…), file-level metrics, top {TOP_K}")
    lines.append("* Split: dev = odd-numbered repositories, test = even-numbered (held out)")
    lines.append("")
    for split in ("all", "dev", "test"):
        if not any(split == "all" or r["split"] == split for rows in results.values() for r in rows):
            continue
        lines += [f"## {split}", "",
                  "| Config | n | Path cand. recall | Acquisition | Hit@5 | Recall@5 | MRR | Miss: path | Miss: content | Miss: rank | Errors | Chunks returned | Median ms |",
                  "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
        for name, rows in results.items():
            subset = [r for r in rows if split == "all" or r["split"] == split]
            s = summarise(subset)
            st = s["stages"]
            path_recall = mean([r.get("path_stage_recall", 0.0) for r in subset])
            lines.append(
                f"| {name} | {s['n']} | {path_recall:.4f} | {s['acquisition']['mean']:.4f} | {s['hit@5']['mean']:.4f} "
                f"[{s['hit@5']['ci95'][0]:.3f}, {s['hit@5']['ci95'][1]:.3f}] | {s['recall@5']['mean']:.4f} | "
                f"{s['mrr']['mean']:.4f} [{s['mrr']['ci95'][0]:.3f}, {s['mrr']['ci95'][1]:.3f}] | "
                f"{st.get('path selection (gold not among path candidates)', 0)} | "
                f"{st.get('content selection (gold path-ranked, not fetched)', 0)} | "
                f"{st.get('ranking (gold fetched, not in top 5)', 0)} | {st.get('error', 0)} | "
                f"{s.get('mean_returned_chunks', 0):.2f} | {s.get('median_ms', 0):.0f} |"
            )
        lines.append("")
        if baseline in results and len(results) > 1:
            lines += [f"Paired difference vs `{baseline}` ({split}; * = 95% CI excludes 0):", "",
                      "| Config | ΔAcquisition | ΔHit@5 | ΔRecall@5 | ΔMRR |", "|---|---:|---:|---:|---:|"]
            base = [r for r in results[baseline] if split == "all" or r["split"] == split]
            for name, rows in results.items():
                if name == baseline:
                    continue
                subset = [r for r in rows if split == "all" or r["split"] == split]
                cells = []
                for metric in METRICS:
                    d, lo, hi = paired_bootstrap_delta([r[metric] for r in subset], [r[metric] for r in base], seed=SEED)
                    star = " *" if lo > 0 or hi < 0 else ""
                    cells.append(f"{d:+.4f} [{lo:+.3f}, {hi:+.3f}]{star}")
                lines.append(f"| {name} | " + " | ".join(cells) + " |")
            lines.append("")

    lines += ["## By repository (first config)", "", "| Repo | Split | Acquisition | Hit@5 | MRR |", "|---|---|---:|---:|---:|"]
    first = next(iter(results.values()))
    by_repo = defaultdict(list)
    for r in first:
        by_repo[r["repository_id"]].append(r)
    for rid in sorted(by_repo):
        s = summarise(by_repo[rid])
        lines.append(f"| {rid} | {split_of(rid)} | {s['acquisition']['mean']:.2f} | {s['hit@5']['mean']:.2f} | {s['mrr']['mean']:.3f} |")
    report = "\n".join(lines) + "\n"
    (out_dir / "report.md").write_text(report, encoding="utf-8")
    return report


def main_cli() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--repos-dir", action="append", type=Path, default=None,
                        help="Folder holding the pinned checkouts (repeatable). Default: evaluation/github_benchmark/repos")
    parser.add_argument("--config", action="append", default=None, help="Configuration(s) to run (default: production)")
    parser.add_argument("--split", choices=["all", "dev", "test"], default="all")
    parser.add_argument("--limit", type=int, default=None, help="Only the first N queries (smoke test)")
    parser.add_argument("--verbose", action="store_true", help="Show the pipeline's own logging")
    parser.add_argument("--list", action="store_true")
    parser.add_argument("--report", type=Path, default=None,
                        help="Rebuild report.md from the <config>.jsonl files in an existing results folder")
    args = parser.parse_args()

    if args.report:
        loaded = {}
        for name in args.config or [p.stem for p in sorted(args.report.glob("*.jsonl"))]:
            with open(args.report / f"{name}.jsonl", encoding="utf-8") as fh:
                loaded[name] = [json.loads(line) for line in fh]
        print(write_report(args.report, loaded, baseline="legacy" if "legacy" in loaded else "production"))
        return

    if args.list:
        for name, config in CONFIGS.items():
            print(f"{name:28s} {config['description']}")
        return

    configs = args.config or ["legacy", "production"]
    for name in configs:
        if name not in CONFIGS:
            raise SystemExit(f"Unknown config {name!r}; see --list")

    dataset = json.loads(QUERIES.read_text(encoding="utf-8"))
    queries = [q for q in dataset["queries"] if args.split == "all" or split_of(q["repository_id"]) == args.split]
    if args.limit:
        queries = queries[: args.limit]

    offline = load_repositories(args.repos_dir or [HERE / "repos"])
    install(offline)

    import backend.main as main  # noqa: E402  (after the offline API is installed)

    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out_dir = RESULTS_DIR / f"github_{stamp}"
    out_dir.mkdir(parents=True, exist_ok=True)

    results: Dict[str, List[Dict[str, Any]]] = {}
    for name in configs:
        print(f"Running {name} on {len(queries)} queries …", flush=True)
        results[name] = run_config(name, queries, main, quiet=not args.verbose)
        with open(out_dir / f"{name}.jsonl", "w", encoding="utf-8") as fh:
            for row in results[name]:
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")

    from evaluation.run_benchmark import _git_commit, _versions  # reuse provenance helpers

    run = {
        "created_utc": stamp, "configs": {n: {k: (v if not callable(v) else v.__name__) for k, v in CONFIGS[n].items()}
                                          for n in configs},
        "queries": {"file": QUERIES.name, "sha256": sha256(QUERIES), "n": len(queries), "split": args.split},
        "repositories": json.loads(REPOSITORIES.read_text(encoding="utf-8"))["repositories"],
        "top_k": TOP_K, "seed": SEED, "git": _git_commit(), "versions": _versions(),
        "embedding_model": os.getenv("FASTEMBED_MODEL", "default (see embedding_provider.py)"),
        "summary": {n: {split: summarise([r for r in rows if split == "all" or r["split"] == split])
                        for split in ("all", "dev", "test")} for n, rows in results.items()},
        "offline_api_requests": offline.requests,
    }
    (out_dir / "run.json").write_text(json.dumps(run, indent=2, ensure_ascii=False), encoding="utf-8")
    print(write_report(out_dir, results, baseline="legacy" if "legacy" in results else configs[0]))
    print(f"Results: {out_dir}")


if __name__ == "__main__":
    main_cli()
