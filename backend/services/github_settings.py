"""
GitHub retrieval settings, read from the environment.

Defaults are the configuration measured best on the GitHub retrieval
benchmark (evaluation/github_benchmark/GITHUB_RETRIEVAL.md):

  GITHUB_PATH_RANKING=fused            legacy path matching + stemmed path BM25
  GITHUB_PREFER_PRIMARY_FILES=true     source files before tests/examples/docs
  GITHUB_QUERY_EXPANSION=true          LLM-suggested file names for file selection
  GITHUB_RELEVANCE_FILTER=false        return top_k chunks instead of filtering
                                       by a 0.30 cosine threshold

Each can be switched back in the Render environment without a redeploy.
"""

from __future__ import annotations

import os
from typing import Any, Dict


def env_flag(name: str, default: bool) -> bool:
    return os.getenv(name, "true" if default else "false").strip().lower() in {"1", "true", "yes", "on"}


def configure_github_retrieval(service: Any, expander: Any) -> Dict[str, Any]:
    """Apply the environment settings to GitHubContentService (`service`)."""
    path_ranking = os.getenv("GITHUB_PATH_RANKING", "fused").strip().lower()
    if path_ranking not in {"fused", "lexical"}:
        raise ValueError(f"GITHUB_PATH_RANKING must be 'fused' or 'lexical', not {path_ranking!r}")
    service.PATH_RANKING = path_ranking
    service.PREFER_PRIMARY_FILES = env_flag("GITHUB_PREFER_PRIMARY_FILES", True)
    service.QUERY_EXPANSION = env_flag("GITHUB_QUERY_EXPANSION", True)
    service.query_expander = staticmethod(expander)
    return {
        "path_ranking": service.PATH_RANKING,
        "prefer_primary_files": service.PREFER_PRIMARY_FILES,
        "query_expansion": service.QUERY_EXPANSION,
        "relevance_filter": relevance_filter_enabled(),
    }


def relevance_filter_enabled() -> bool:
    return env_flag("GITHUB_RELEVANCE_FILTER", False)
