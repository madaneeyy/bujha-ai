"""
Repository path ranking helpers for GitHub file selection.

The first stage of GitHub retrieval only sees file paths (fetching every file
would cost one API call each). The legacy scorer in GitHubContentService
matches query words against paths literally. Two weaknesses showed up on the
GitHub benchmark (evaluation/github_benchmark):

  * no morphology: "routing" does not match RouterFunctions, "binding" does
    not match DataBinder, "processing" does not match LifecycleProcessor;
  * a single exact filename match (Lifecycle.java) outranks a file whose name
    combines several query concepts (DefaultLifecycleProcessor.java).

This module ranks paths with BM25 over stemmed path tokens: directory and
file names are split on separators and camelCase, stemmed, and the file name
counts twice. IDF is computed over the repository's own paths, so tokens that
occur everywhere ("src", "main", "java", the project name) carry little
weight without any hand-written stop list.

It also classifies paths by role (test, example, benchmark, documentation,
primary source) so that callers can prefer primary source files unless the
question asks for tests, examples, benchmarks or documentation.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from functools import lru_cache
from pathlib import PurePosixPath
from typing import Dict, Iterable, List, Sequence, Set

try:  # fastembed depends on py-rust-stemmers, so it is installed with the backend
    from py_rust_stemmers import SnowballStemmer

    _SNOWBALL = SnowballStemmer("english")
except Exception:  # pragma: no cover - fallback keeps ranking usable without it
    _SNOWBALL = None

_TOKEN_RE = re.compile(r"[A-Z]+(?=[A-Z][a-z])|[A-Z]?[a-z]+|[A-Z]+|\d+")

# Words that describe the *question*, not the code being asked about.
QUESTION_WORDS = {
    "a", "an", "and", "are", "as", "at", "be", "been", "being", "by", "can",
    "could", "did", "do", "does", "for", "from", "how", "in", "into", "is",
    "it", "its", "may", "might", "of", "on", "or", "should", "that", "the",
    "their", "them", "then", "there", "these", "this", "those", "to", "was",
    "what", "when", "where", "which", "while", "who", "why", "will", "with",
    "would", "before", "after", "between", "across", "within", "without",
    "one", "other", "such", "each", "all", "any", "its", "own", "so", "than",
    "implemented", "implementation", "defined", "definition", "located",
    "represented", "handled", "code", "logic", "file", "files", "project",
    "repository", "repo", "codebase", "framework", "library",
}

TEST_DIRS = {"test", "tests", "testing", "__tests__", "spec", "specs", "testdata",
             "testfixtures", "fixtures", "e2e", "testscripts"}
EXAMPLE_DIRS = {"example", "examples", "demo", "demos", "sample", "samples"}
BENCHMARK_DIRS = {"benchmark", "benchmarks", "bench"}
DOC_DIRS = {"doc", "docs", "documentation"}
DOC_SUFFIXES = {".md", ".mdx", ".rst", ".txt", ".adoc"}

ROLE_WORDS = {
    "test": {"test", "tests", "testing", "spec", "specs", "fixture", "fixtures", "assert", "assertion"},
    "example": {"example", "examples", "sample", "samples", "demo", "demos", "tutorial"},
    "benchmark": {"benchmark", "benchmarks", "performance"},
    "docs": {"doc", "docs", "documentation", "documented", "document", "readme", "guide",
             "tutorial", "changelog", "history", "release", "notes", "manual", "users"},
}


@lru_cache(maxsize=65536)
def stem(word: str) -> str:
    """Snowball stem plus agent-noun folding: router/routing -> rout,
    binder/binding -> bind, processor/processing -> process."""
    word = word.lower()
    base = _SNOWBALL.stem_word(word) if _SNOWBALL else word
    for suffix in ("er", "or"):
        if base.endswith(suffix) and len(base) - len(suffix) >= 4:
            base = base[: -len(suffix)]
            if len(base) >= 3 and base[-1] == base[-2] and base[-1] not in "aeious":
                base = base[:-1]  # mapper -> mapp -> map
            break
    return base


def split_words(text: str) -> List[str]:
    """Split identifiers and prose into lowercase words (camelCase aware)."""
    words: List[str] = []
    for chunk in re.split(r"[^A-Za-z0-9]+", text):
        words.extend(w.lower() for w in _TOKEN_RE.findall(chunk))
    return words


def query_tokens(query: str) -> List[str]:
    seen: Set[str] = set()
    tokens: List[str] = []
    for word in split_words(query):
        if len(word) < 2 or word in QUESTION_WORDS:
            continue
        token = stem(word)
        if token not in seen:
            seen.add(token)
            tokens.append(token)
    return tokens


def path_tokens(path: str) -> List[str]:
    """Stemmed tokens of a path; file-name tokens are counted twice."""
    pure = PurePosixPath(path.replace("\\", "/"))
    directory_words = [w for part in pure.parent.parts for w in split_words(part)]
    name_words = split_words(pure.stem)
    return [stem(w) for w in directory_words] + [stem(w) for w in name_words] * 2


def bm25_path_scores(paths: Sequence[str], query: str, k1: float = 1.2, b: float = 0.75) -> Dict[str, float]:
    """BM25 score of every path against the query (0 when nothing matches)."""
    return _bm25({p: path_tokens(p) for p in paths}, query, k1=k1, b=b)


def bm25_text_scores(texts: Dict[str, str], query: str, k1: float = 1.2, b: float = 0.75) -> Dict[str, float]:
    """BM25 score of each document's text (identifiers split and stemmed)."""
    return _bm25({key: [stem(w) for w in split_words(text) if len(w) > 1] for key, text in texts.items()},
                 query, k1=k1, b=b)


def _bm25(tokenised: Dict[str, List[str]], query: str, k1: float, b: float) -> Dict[str, float]:
    paths = list(tokenised)
    terms = query_tokens(query)
    if not terms or not paths:
        return {p: 0.0 for p in paths}
    docs = [Counter(tokenised[p]) for p in paths]
    lengths = [sum(d.values()) for d in docs]
    avg_len = (sum(lengths) / len(lengths)) or 1.0
    n = len(docs)
    df = Counter(t for d in docs for t in set(d) if t in terms)
    idf = {t: math.log(1 + (n - df[t] + 0.5) / (df[t] + 0.5)) for t in terms if df[t]}
    scores: Dict[str, float] = {}
    for path, doc, length in zip(paths, docs, lengths):
        score = 0.0
        for term, weight in idf.items():
            tf = doc.get(term, 0)
            if tf:
                score += weight * tf * (k1 + 1) / (tf + k1 * (1 - b + b * length / avg_len))
        scores[path] = score
    return scores


def path_role(path: str) -> str:
    pure = PurePosixPath(path.replace("\\", "/"))
    parts = {p.lower() for p in pure.parent.parts}
    name = pure.name.lower()
    stem_name = pure.stem
    if (
        parts & TEST_DIRS
        or name.startswith("test_")
        or re.search(r"(^|[._-])(test|spec)s?\.[a-z0-9]+$", name)
        or re.search(r"_test\.[a-z0-9]+$", name)
        or re.search(r"(Tests?|IT)$", stem_name) and stem_name[:1].isupper()
    ):
        return "test"
    if parts & BENCHMARK_DIRS:
        return "benchmark"
    if parts & EXAMPLE_DIRS:
        return "example"
    if parts & DOC_DIRS or pure.suffix.lower() in DOC_SUFFIXES:
        return "docs"
    return "primary"


def wanted_roles(query: str) -> Set[str]:
    """Roles the question explicitly asks about (primary source is always wanted)."""
    words = set(split_words(query))
    return {"primary"} | {role for role, cues in ROLE_WORDS.items() if words & cues}


def fuse_rankings(rankings: Iterable[Sequence[str]], k: int = 60,
                  weights: Sequence[float] | None = None) -> List[str]:
    """(Weighted) reciprocal-rank fusion of several ordered path lists."""
    rankings = list(rankings)
    weights = list(weights) if weights is not None else [1.0] * len(rankings)
    scores: Dict[str, float] = {}
    for ranking, weight in zip(rankings, weights):
        for rank, path in enumerate(ranking, start=1):
            scores[path] = scores.get(path, 0.0) + weight / (k + rank)
    return sorted(scores, key=lambda p: (-scores[p], len(p), p))
